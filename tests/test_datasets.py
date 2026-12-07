"""Unit tests for dataset-aware pixel/normalized conversions."""

import unittest

import torch

from src.datasets import to_normalized, to_pixel


class TestDatasets(unittest.TestCase):
    def test_round_trip_chw_and_bchw(self):
        gen = torch.Generator().manual_seed(0)
        for ds in ("cifar10", "gtsrb"):
            x_chw = torch.rand((3, 32, 32), generator=gen)
            x_bchw = torch.rand((4, 3, 32, 32), generator=gen)
            self.assertTrue(
                torch.allclose(to_pixel(to_normalized(x_chw, ds), ds), x_chw, atol=1e-6)
            )
            self.assertTrue(
                torch.allclose(to_pixel(to_normalized(x_bchw, ds), ds), x_bchw, atol=1e-6)
            )

    def test_gtsrb_regression_not_cifar_stats(self):
        # GTSRB extreme dark pixel (0.0) normalizes to -1.0; white (1.0) normalizes to +1.0.
        # Under GTSRB stats it maps cleanly to [0.0, 1.0]; under CIFAR stats it falls outside [0, 1].
        pixels = torch.zeros((2, 3, 4, 4))
        pixels[1] = 1.0
        gtsrb_norm = to_normalized(pixels, "gtsrb")

        recovered_gtsrb = to_pixel(gtsrb_norm, "gtsrb")
        self.assertTrue(torch.allclose(recovered_gtsrb, pixels, atol=1e-6))

        wrong_cifar = to_pixel(gtsrb_norm, "cifar10")
        self.assertLess(float(wrong_cifar[0].min().item()), 0.25)
        self.assertGreater(float(wrong_cifar[0].max().item()), 0.28)
        self.assertFalse(torch.allclose(wrong_cifar, pixels, atol=1e-2))


if __name__ == "__main__":
    unittest.main()
