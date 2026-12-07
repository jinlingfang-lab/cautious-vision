"""Dataset registry, loader dispatch, and dataset-aware pixel normalization."""

import torch

from src.data import CIFAR10_MEAN, CIFAR10_STD
from src.data import get_dataloaders as get_cifar10_dataloaders
from src.gtsrb import MEAN as GTSRB_MEAN
from src.gtsrb import STD as GTSRB_STD
from src.gtsrb import get_dataloaders as get_gtsrb_dataloaders

SPECS = {
    "cifar10": (CIFAR10_MEAN, CIFAR10_STD),
    "gtsrb": (GTSRB_MEAN, GTSRB_STD),
}


def _stats(dataset: str, ref: torch.Tensor):
    if dataset not in SPECS:
        raise ValueError(f"unknown dataset: {dataset}")
    mean, std = SPECS[dataset]
    mean_t = torch.tensor(mean, dtype=ref.dtype, device=ref.device).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=ref.dtype, device=ref.device).view(3, 1, 1)
    return mean_t, std_t


def to_pixel(x: torch.Tensor, dataset: str = "cifar10") -> torch.Tensor:
    """Undo dataset normalization on CHW or BCHW tensors into [0, 1] space."""
    mean, std = _stats(dataset, x)
    return x * std + mean


def to_normalized(x: torch.Tensor, dataset: str = "cifar10") -> torch.Tensor:
    """Apply dataset normalization to CHW or BCHW pixel tensors."""
    mean, std = _stats(dataset, x)
    return (x - mean) / std


def get_dataloaders(config):
    """Dispatch to the configured dataset's loader factory."""
    if config.dataset == "gtsrb":
        return get_gtsrb_dataloaders(config)
    if config.dataset == "cifar10":
        return get_cifar10_dataloaders(config)
    raise ValueError(f"unknown dataset: {config.dataset}")
