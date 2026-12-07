"""Configuration, device selection, and reproducibility helpers."""

import random
from dataclasses import dataclass, asdict

import numpy as np
import torch


@dataclass
class Config:
    """All hyperparameters in one place so a run is easy to read and reproduce."""

    # Data
    dataset: str = "cifar10"
    data_dir: str = "data"
    num_workers: int = 0

    # Model
    num_classes: int = 10

    # Training
    batch_size: int = 128
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 1e-4

    # Hardware & reproducibility
    device: str = "auto"
    seed: int = 42
    split_seed: int = 42

    # Outputs
    output_dir: str = "outputs"

    def to_dict(self) -> dict:
        return asdict(self)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch for reproducible results."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(requested: str) -> torch.device:
    """Resolve the device: 'auto' picks CUDA when available, otherwise CPU."""
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)

