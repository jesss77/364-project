import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/live"), str(ROOT / "scripts/train")]
from local_dashboard import LocalController, LocalDashboard
from run_live import parse_args


def wrist_batch():
    return [{"name": "wrist motion", "time": 1_790_000_000_000_000_000 + i * 10_000_000,
             "values": {"accelerationX": 1, "accelerationY": 2, "accelerationZ": 3,
                        "rotationRateX": .1, "rotationRateY": .2, "rotationRateZ": .3,
                        "gravityX": 0, "gravityY": 0, "gravityZ": 9.80665}}
            for i in range(350)]


class LocalSetupTests(unittest.TestCase):
    def setUp(self):
        self.dashboard = LocalDashboard(listen_port=0, ui_port=0)
        self.dashboard.start()
        self.ui = f"http://127.0.0.1:{self.dashboard.ui_server.server_port}"
        self.push = f"http://127.0.0.1:{self.dashboard.push_server.server_port}"

    def tearDown(self):
        self.dashboard.close()

    def request(self, base, path, body=None, headers=None):
        req = Request(base + path, data=None if body is None else json.dumps(body).encode(),
                      headers=headers or ({"Content-Type": "application/json"} if body is not None else {}))
        try:
            response = urlopen(req, timeout=5)
        except HTTPError as error:
            response = error
        with response:
            return response.status, json.loads(response.read())

    def start(self, source="phone", run="fd1_cnn_causal_la1_rot90", meal=None):
        return self.request(self.ui, "/start", {"sensor_source": source, "gesture_run": run, "meal_run": meal})

    def test_catalog_and_idle_state_are_local_and_do_not_load_a_session(self):
        code, catalog = self.request(self.ui, "/models")
        self.assertEqual(code, 200)
        self.assertEqual(catalog["sensor_sources"], ["phone", "watch"])
        self.assertEqual(catalog["defaults"]["sensor_source"], "phone")
        self.assertIn("fd1_cnn_causal_la1_rot90", {m["run"] for m in catalog["gesture"]})
        self.assertIn("fd1_cnn_causal_la1_rot180", {m["run"] for m in catalog["gesture"]})
        self.assertIn("clemson_cnn_pw_none", {m["run"] for m in catalog["meal"]})
        self.assertIsNone(self.dashboard.controller.session)
        self.assertFalse(self.request(self.ui, "/state")[1]["local"]["running"])
        self.assertEqual(self.request(self.push, "/", {"payload": []})[0], 409)

    def test_phone_watch_model_restart_and_stable_push_url(self):
        code, first = self.start()
        self.assertEqual(code, 200)
        self.assertEqual(first["info"]["sensor_source"], "phone")
        first_id = self.dashboard.controller.session.id
        self.assertEqual(self.start("watch")[0], 409)
        self.assertEqual(self.dashboard.controller.session.id, first_id)
        self.request(self.ui, "/stop", {})
        code, second = self.start("watch", "fd1_cnn_causal_cw_none")
        self.assertEqual(code, 200)
        self.assertEqual(second["info"]["sensor_source"], "watch")
        self.assertEqual(second["info"]["gesture_model"], "fd1_cnn_causal_cw_none")
        self.assertNotEqual(self.dashboard.controller.session.id, first_id)
        self.assertEqual(second["counts"], {"bite": 0, "sip": 0})
        self.assertEqual(second["time"], 0)
        self.assertEqual(first["local"]["push_url"], second["local"]["push_url"])

    def test_watch_input_reaches_selected_model_and_stop_is_idempotent(self):
        self.assertEqual(self.start("watch")[0], 200)
        self.assertEqual(self.request(self.push, "/", {"payload": wrist_batch()})[0], 200)
        session = self.dashboard.controller.session
        self.assertGreater(len(session.gestures.samples), 40)
        np.testing.assert_allclose(session.gestures.samples[:, 0], 1)
        code, stopped = self.request(self.ui, "/stop", {})
        self.assertEqual(code, 200)
        self.assertTrue(stopped["finished"])
        self.assertFalse(stopped["local"]["running"])
        again = self.request(self.ui, "/stop", {})[1]
        self.assertEqual(again["counts"], stopped["counts"])
        self.assertEqual(again["all_events"], stopped["all_events"])
        self.assertEqual(self.request(self.push, "/", {"payload": wrist_batch()})[0], 409)

    def test_meal_selection_does_not_carry_into_a_new_session(self):
        code, state = self.start(meal="clemson_cnn_pw_none")
        self.assertEqual(code, 200)
        self.assertIsNotNone(state["meal"])
        self.assertEqual(state["meal"]["history"], [])
        self.request(self.ui, "/stop", {})
        state = self.start()[1]
        self.assertIsNone(state["meal"])
        self.assertIsNone(state["info"]["meal_model"])

    def test_invalid_setup_and_listener_boundaries(self):
        self.assertEqual(self.start(run="missing")[0], 400)
        self.assertIsNone(self.dashboard.controller.session)
        self.assertEqual(self.request(self.push, "/models")[0], 404)
        self.assertEqual(self.request(self.ui, "/push", {})[0], 404)
        self.assertEqual(self.request(self.ui, "/start", {}, {
            "Content-Type": "application/json", "Origin": "https://elsewhere.example"})[0], 403)


class LocalSaveTests(unittest.TestCase):
    def test_recordings_have_unique_names_and_are_closed_on_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            control = LocalController(save_path=Path(directory) / "recording.jsonl")
            options = {"gesture_run": "fd1_cnn_causal_la1_rot90", "sensor_source": "watch"}
            try:
                control.start(options)
                control.push({"payload": wrist_batch()})
                first = control.recording
                control.stop()
                self.assertIsNone(control.save_file)
                self.assertEqual(len(first.read_text().splitlines()), 1)
                control.start(options)
                self.assertNotEqual(control.recording, first)
            finally:
                control.stop()


class LocalSetupCliTests(unittest.TestCase):
    def test_setup_accepts_no_model_but_fixed_mode_still_requires_one(self):
        with patch.object(sys, "argv", ["run_live.py", "--setup", "--listen", "8000", "--ui", "8050"]):
            args = parse_args()
            self.assertTrue(args.setup)
            self.assertIsNone(args.gesture_run)
        for argv in (["--listen", "8000"], ["--setup", "--replay", "file.csv", "--ui", "8050"],
                     ["--setup", "--listen", "8000", "--ui", "8000"]):
            with self.subTest(argv=argv), patch.object(sys, "argv", ["run_live.py", *argv]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args()

    def test_fixed_model_cli_defaults_are_preserved(self):
        with patch.object(sys, "argv", ["run_live.py", "--gesture-run", "fd1_cnn_causal_cw_none", "--replay", "file.csv"]):
            args = parse_args()
            self.assertFalse(args.setup)
            self.assertEqual(args.sensor_source, "phone")
            self.assertEqual(args.gesture_run, "fd1_cnn_causal_cw_none")


if __name__ == "__main__":
    unittest.main()
