import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/train")]

from common import add_sensor_noise, augment_window


class SensorNoiseTests(unittest.TestCase):
    def test_zero_augmentation_returns_a_copy(self):
        x = np.arange(60, dtype=np.float32).reshape(10, 6)
        result = add_sensor_noise(x)
        np.testing.assert_array_equal(result, x)
        self.assertIsNot(result, x)

    def test_noise_and_bias_follow_training_channel_scales(self):
        x = np.zeros((100, 6), dtype=np.float32)
        std = np.array([1, 2, 3, 4, 5, 6], dtype=np.float32)
        result = add_sensor_noise(
            x,
            noise_std=0.5,
            bias_std=0.25,
            std=std,
            rng=np.random.default_rng(42),
        )
        self.assertEqual(result.shape, x.shape)
        self.assertTrue(np.isfinite(result).all())

        np.testing.assert_allclose(
            result.std(axis=0),
            np.sqrt(0.25 ** 2 + 0.5 ** 2) * std,
            rtol=0.20,
            atol=0.20,
        )

    def test_noise_and_rotation_are_deterministic(self):
        x = np.random.default_rng(7).normal(size=(320, 6)).astype(np.float32)
        std = np.ones(6, dtype=np.float32)
        kwargs = {
            "max_degrees": 90,
            "noise_std": 0.1,
            "bias_std": 0.05,
            "scale_std": 0.02,
            "std": std,
        }
        first = augment_window(
            x,
            rng=np.random.default_rng(123),
            **kwargs,
        )
        second = augment_window(
            x,
            rng=np.random.default_rng(123),
            **kwargs,
        )
        np.testing.assert_array_equal(first, second)

    def test_negative_parameters_are_rejected(self):
        x = np.zeros((10, 6), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            add_sensor_noise(x, noise_std=-0.1)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            add_sensor_noise(x, bias_std=-0.1)


if __name__ == "__main__":
    unittest.main()
