"""Unit tests for synthetic corruptions."""

import unittest

import torch

from src.corruptions import CORRUPTIONS, corrupt


class TestCorruptions(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator(device="cpu").manual_seed(123)
        # Smooth + textured batch so blur/jpeg/low_res also vary measurably with severity.
        base = torch.rand((4, 3, 32, 32), generator=gen)
        self.x = base

    def test_shape_bounds_and_determinism(self):
        for name in CORRUPTIONS:
            for severity in range(1, 6):
                out1 = corrupt(self.x, name, severity, seed=77)
                out2 = corrupt(self.x, name, severity, seed=77)
                self.assertEqual(out1.shape, self.x.shape, f"{name} s={severity}")
                self.assertGreaterEqual(float(out1.min().item()), 0.0, f"{name} s={severity}")
                self.assertLessEqual(float(out1.max().item()), 1.0, f"{name} s={severity}")
                self.assertTrue(torch.equal(out1, out2), f"{name} s={severity} not deterministic")

    def test_distortion_increases_with_severity(self):
        for name in CORRUPTIONS:
            diffs = []
            for severity in range(1, 6):
                out = corrupt(self.x, name, severity, seed=100 + severity)
                diffs.append(float((out - self.x).abs().mean().item()))
            self.assertGreater(
                diffs[-1],
                diffs[0],
                f"{name}: expected sev5 ({diffs[-1]:.5f}) > sev1 ({diffs[0]:.5f})",
            )
            for s in range(4):
                self.assertGreaterEqual(
                    diffs[s + 1] + 1e-4,
                    diffs[s],
                    f"{name}: non-monotone diffs {diffs}",
                )

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            corrupt(self.x, "unknown_kind", 1, seed=0)
        with self.assertRaises(ValueError):
            corrupt(self.x, "gaussian_noise", 6, seed=0)


if __name__ == "__main__":
    unittest.main()
