import contextlib
import io
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/train")]
import personalize_fd1 as q5


class MemoryStore:
    def __init__(self, arrays):
        self.arrays = arrays
        self.calls = []

    def get(self, filename):
        self.calls.append(filename)
        return self.arrays[filename]


def row(filename, participant, start=0, end=960):
    return {"file": filename, "participant_id": str(participant),
            "start_sample": str(start), "end_sample": str(end),
            "other_samples": str(end - start - 20),
            "eating_samples": "20", "drinking_samples": "0"}


class FoldNormalizationTests(unittest.TestCase):
    def test_full_recordings_count_once_despite_overlapping_windows(self):
        a = np.arange(60, dtype=np.float32).reshape(10, 6)
        b = np.arange(24, dtype=np.float32).reshape(4, 6) + 100
        store = MemoryStore({"a": (a, None), "b": (b, None)})
        rows = [row("a", 2, 0, 6), row("a", 2, 2, 8), row("b", 3, 0, 3)]
        mean, std, audit = q5.compute_fold_normalization(rows, store, {1}, chunk_samples=3)
        expected = np.vstack([a, b]).astype(np.float64)
        np.testing.assert_allclose(mean, expected.mean(axis=0), rtol=1e-6)
        np.testing.assert_allclose(std, expected.std(axis=0), rtol=1e-6)
        self.assertEqual(store.calls, ["a", "b"])
        self.assertEqual(audit["training_samples"], 14)
        self.assertEqual(audit["training_files"], 2)
        self.assertEqual(audit["training_participants"], [2, 3])
        self.assertEqual(audit["held_out_participants"], [1])
        self.assertEqual(mean.dtype, np.float32)
        self.assertEqual(std.dtype, np.float32)

    def test_held_out_values_never_enter_statistics(self):
        train = np.arange(36, dtype=np.float32).reshape(6, 6)
        store = MemoryStore({"train": (train, None), "held": (train * 1e8, None)})
        first = q5.compute_fold_normalization([row("train", 0)], store, {1})
        store.arrays["held"] = (np.full((6, 6), np.nan), None)
        second = q5.compute_fold_normalization([row("train", 0)], store, {1})
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        self.assertNotIn("held", store.calls)
        with self.assertRaisesRegex(ValueError, "Held-out participant"):
            q5.compute_fold_normalization([row("held", 1)], store, {1})

    def test_different_folds_use_different_training_users(self):
        a = np.arange(36, dtype=np.float32).reshape(6, 6)
        store = MemoryStore({"a": (a, None), "b": (a + 1000, None)})
        mean_a, _, _ = q5.compute_fold_normalization([row("a", 0)], store, {1})
        mean_b, _, _ = q5.compute_fold_normalization([row("b", 1)], store, {0})
        np.testing.assert_allclose(mean_b - mean_a, 1000)

    def test_small_variance_at_large_offset_is_stable(self):
        x = 1e9 + np.arange(72, dtype=np.float64).reshape(12, 6)
        mean, std, _ = q5.compute_fold_normalization([row("x", 0)], MemoryStore({"x": (x, None)}), {1}, chunk_samples=2)
        np.testing.assert_allclose(mean, x.mean(axis=0).astype(np.float32))
        np.testing.assert_allclose(std, x.std(axis=0), rtol=1e-6)

    def test_invalid_recordings_fail_before_training(self):
        for data in [np.empty((0, 6)), np.ones((4, 5)), np.ones((4, 6)), np.full((4, 6), np.nan), np.full((4, 6), np.inf)]:
            with self.subTest(shape=data.shape), self.assertRaises(ValueError):
                q5.compute_fold_normalization([row("x", 0)], MemoryStore({"x": (data, None)}), {1})
        with self.assertRaisesRegex(ValueError, "No training recordings"):
            q5.compute_fold_normalization([], MemoryStore({}), {1})

    def test_conflicting_file_owner_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Conflicting participant"):
            q5.compute_fold_normalization([row("x", 0), row("x", 1)], MemoryStore({}), {2})


class FoldPipelineTests(unittest.TestCase):
    def synthetic_data(self):
        arrays, rows = {}, []
        for participant in [0, 1]:
            filename = f"participant_{participant}_R.npz"
            # Every channel varies; held-out users have deliberately different means.
            x = np.arange(1280 * 6, dtype=np.float32).reshape(1280, 6) / 100 + participant * 100
            y = np.zeros(1280, dtype=np.uint8)
            y[10:30] = 1
            arrays[filename] = (x, y)
            rows.append(row(filename, participant))
        return MemoryStore(arrays), rows

    def arguments(self):
        return Namespace(model="cnn", causal=False, folds=None, folds_file="fixture",
                         random_folds=0, budgets=[1], modes=["head"], epochs=1,
                         max_train_windows=0, batch_size=1, lr=.001,
                         adapt_epochs=1, adapt_lr_head=.001, adapt_lr_all=.0001,
                         class_weight="none", min_event_seconds=.5,
                         merge_gap_seconds=.25, seed=42, device="cpu", run_name="fixture")

    def run_fixture(self, folder, stack, mocked_training):
        store, rows = self.synthetic_data()
        args = self.arguments()
        run = Path(folder) / "results/runs/fixture"
        run.mkdir(parents=True)
        for name, value in [("ROOT", Path(folder)), ("parse_args", lambda: args),
                            ("RecordingStore", lambda *_: store), ("read_all_windows", lambda: rows),
                            ("load_folds", lambda *_: ([[0], [1]], "fixture")),
                            ("make_run_dir", lambda *_: run)]:
            stack.enter_context(patch.object(q5, name, value))
        if mocked_training:
            training = {}

            def train(rows, _, mean, std, *args):
                training[int(rows[0]["participant_id"])] = (mean.copy(), std.copy())
                return torch.nn.Identity(), None

            def score(_, files, store, mean, std, *args):
                held = int(next(iter(files)).split("_")[1])
                expected = training[1 - held]
                np.testing.assert_array_equal(mean, expected[0])
                np.testing.assert_array_equal(std, expected[1])
                return {"eating_f1": .5, "drinking_f1": .5, "bite_f1": .5, "bite_count_error": 1}

            def tune(base, rows, store, mean, std, *args):
                held = int(rows[0]["file"].split("_")[1])
                np.testing.assert_array_equal(mean, training[1 - held][0])
                np.testing.assert_array_equal(std, training[1 - held][1])
                return base

            stack.enter_context(patch.object(q5, "train_base", train))
            stack.enter_context(patch.object(q5, "score_region", score))
            stack.enter_context(patch.object(q5, "fine_tune", tune))
        return run

    def assert_outputs(self, run):
        config = json.loads((run / "config.json").read_text())
        results = json.loads((run / "personalization.json").read_text())
        self.assertEqual(results["participants"], 2)
        self.assertEqual(results["normalization_policy"], "fold_training_recordings")
        self.assertEqual(config["normalization_files"], results["normalization_files"])
        for fold, held in [(0, 0), (1, 1)]:
            norm = json.loads((run / f"fold_{fold}/normalization.json").read_text())
            self.assertEqual(norm["training_participants"], [1 - held])
            self.assertEqual(norm["held_out_participants"], [held])
            self.assertEqual(norm["training_samples"], 1280)
            person = next(p for p in results["per_participant"] if p["participant_id"] == held)
            self.assertEqual(person["normalization_file"], f"fold_{fold}/normalization.json")
        return results

    def test_base_adaptation_and_scoring_share_the_correct_frozen_statistics(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
            run = self.run_fixture(folder, stack, mocked_training=True)
            with contextlib.redirect_stdout(io.StringIO()):
                q5.main()
            self.assert_outputs(run)

    def test_real_cpu_training_adaptation_and_scoring_on_tiny_synthetic_fold(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
            run = self.run_fixture(folder, stack, mocked_training=False)
            with contextlib.redirect_stdout(io.StringIO()):
                q5.main()
            result = self.assert_outputs(run)
            self.assertTrue(all(np.isfinite(value) for scores in result["averages"].values() for value in scores.values()))

    def test_existing_results_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
            run = self.run_fixture(folder, stack, mocked_training=True)
            saved = run / "config.json"
            saved.write_text('{"previous_result": true}')
            with self.assertRaisesRegex(SystemExit, "Choose a new --run-name"):
                q5.main()
            self.assertEqual(json.loads(saved.read_text()), {"previous_result": True})


if __name__ == "__main__":
    unittest.main()
