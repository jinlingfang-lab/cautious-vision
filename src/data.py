"""Data loading and augmentation for CIFAR-10."""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


# Standard per-channel statistics of CIFAR-10, used for normalization.
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


def get_transforms(train: bool) -> transforms.Compose:
    """Build the image preprocessing pipeline.

    Training images get random augmentation (crop + flip) so the model sees a
    slightly different version every epoch, which reduces overfitting.
    Validation/test images only get the fixed normalization.
    """
    if train:
        return transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )


def get_dataloaders(config):
    """Download CIFAR-10 (once) and return train/validation/test loaders.

    CIFAR-10 only ships a train split and a test split. We hold out 10% of the
    train split as a validation set to tune hyperparameters honestly, then
    report final numbers on the untouched test set.
    """
    train_transform = get_transforms(train=True)
    eval_transform = get_transforms(train=False)

    full_train = datasets.CIFAR10(
        root=config.data_dir, train=True, download=True, transform=train_transform
    )
    test_set = datasets.CIFAR10(
        root=config.data_dir, train=False, download=True, transform=eval_transform
    )

    generator = torch.Generator().manual_seed(config.seed)
    train_size = int(0.9 * len(full_train))
    val_size = len(full_train) - train_size
    train_set, val_set = random_split(
        full_train, [train_size, val_size], generator=generator
    )

    loader_kwargs = dict(batch_size=config.batch_size, num_workers=config.num_workers)
    train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_set, shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader, full_train.classes

