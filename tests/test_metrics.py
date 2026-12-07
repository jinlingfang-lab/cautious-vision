"""Unit tests for calibration, selective prediction, and failure metrics."""

import math
import unittest

import torch

from src.metrics import aurc, expected_calibration_error, failure_auroc


class TestMetrics(unittest.TestCase):
    def test_failure_auroc_perfect_constant_and_ties(self):
        conf = torch.tensor([0.9, 0.8, 0.2, 0.1])
        correct = torch.tensor([1.0, 1.0, 0.0, 0.0])
        self.assertAlmostEqual(failure_auroc(conf, correct), 1.0, places=6)

        const_conf = torch.full((6,), 0.5)
        mixed_correct = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
        self.assertAlmostEqual(failure_auroc(const_conf, mixed_correct), 0.5, places=6)

        # Tied middle values: conf [0.9, 0.5, 0.5, 0.1], correct [1, 1, 0, 0]
        # Ranks: 0.1->1 (neg), 0.5->2.5 (pos & neg), 0.9->4 (pos) => sum_pos=6.5, U=6.5-3=3.5, AUROC=3.5/4=0.875
        tie_conf = torch.tensor([0.9, 0.5, 0.5, 0.1])
        tie_correct = torch.tensor([1.0, 1.0, 0.0, 0.0])
        self.assertAlmostEqual(failure_auroc(tie_conf, tie_correct), 0.875, places=6)

        all_right = torch.tensor([1.0, 1.0, 1.0])
        self.assertTrue(math.isnan(failure_auroc(torch.tensor([0.9, 0.8, 0.7]), all_right)))

    def test_aurc(self):
        conf = torch.tensor([0.9, 0.8, 0.7])
        all_correct = torch.tensor([1.0, 1.0, 1.0])
        self.assertAlmostEqual(aurc(conf, all_correct), 0.0, places=6)

        # Sorted by conf desc: correct=[1, 0, 1] -> errors=[0, 1, 0] -> risks=[0/1, 1/2, 1/3] -> mean=5/18
        mixed = torch.tensor([1.0, 0.0, 1.0])
        self.assertAlmostEqual(aurc(conf, mixed), 5.0 / 18.0, places=6)

    def test_ece_zero_when_calibrated(self):
        # Bin 1 (0.2..0.266..): 10 items at conf=0.25 with 2 or 3? Use 4 items: 1 right, 3 wrong -> acc=0.25
        # Bin 2 (~0.8): 5 items at conf=0.8 with 4 right, 1 wrong -> acc=0.8
        conf = torch.tensor([0.25] * 4 + [0.8] * 5)
        correct = torch.tensor([1.0, 0.0, 0.0, 0.0] + [1.0, 1.0, 1.0, 1.0, 0.0])
        self.assertAlmostEqual(expected_calibration_error(conf, correct, bins=15), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
