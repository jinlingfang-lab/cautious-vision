"""Unit tests for the CNN model."""

import unittest

import torch

from src.model import build_model


class TestModel(unittest.TestCase):
    def test_forward_shape_43_classes(self):
        model = build_model(43)
        x = torch.randn(2, 3, 32, 32)
        out = model(x)
        self.assertEqual(tuple(out.shape), (2, 43))


if __name__ == "__main__":
    unittest.main()
