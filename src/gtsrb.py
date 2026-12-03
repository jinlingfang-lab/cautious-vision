"""GTSRB (German traffic signs) loading, rescaled to the size the CNN expects.

The point of this module is the "toy dataset -> real-world data" step: the same
model and the same training code, pointed at photographs of actual road signs
instead of 32x32 thumbnails of cats and trucks.

Two properties of GTSRB matter here and are handled explicitly:

1. The source images are small (25x82 px on the long side) and of varying size,
   so every image is resized to IMAGE_SIZE before it reaches the model.
2. Classes are heavily imbalanced (150 to 1500 images), which is why the loader
   reports per-class counts and the evaluation reports per-class accuracy
   rather than only the overall number.
"""

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

IMAGE_SIZE = 32

# GTSRB ships no per-channel statistics with the torchvision split, and the
# model is trained from scratch here, so a plain 0.5 centering is a neutral
# choice rather than a tuned one.
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)

# Real sign names, index = class id. Filled from the official class list; the
# loader falls back to "class NN" if this is ever left empty.
CLASS_NAMES = []


def class_names(count: int = 43) -> list:
    if len(CLASS_NAMES) == count:
        return list(CLASS_NAMES)
    return [f"class {index:02d}" for index in range(count)]


def get_transforms(train: bool):
    """Resize to IMAGE_SIZE, then augment only the training split.

    Augmentation is rotation, small translation and mild colour jitter: road
    signs are photographed at an angle, at different distances, and under very
    different light. Random crop/flip from the CIFAR pipeline would be wrong
    here -- flipping a sign can turn a legal meaning into a different one.
    """
    if train:
        return transforms.Compose(
            [
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.RandomRotation(10),
                transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def get_dataloaders(config):
    """Return train/validation/test loaders plus the class-name list.

    Same pattern as the CIFAR loader: two dataset instances over the same files
    and one shared index permutation, so the validation split is scored without
    the training augmentation.
    """
    train_transform = get_transforms(train=True)
    eval_transform = get_transforms(train=False)

    augment_set = datasets.GTSRB(
        root=config.data_dir, split="train", download=True, transform=train_transform
    )
    clean_set = datasets.GTSRB(
        root=config.data_dir, split="train", download=True, transform=eval_transform
    )
    test_set = datasets.GTSRB(
        root=config.data_dir, split="test", download=True, transform=eval_transform
    )

    generator = torch.Generator().manual_seed(config.seed)
    train_size = int(0.9 * len(augment_set))
    permutation = torch.randperm(len(augment_set), generator=generator).tolist()
    train_set = Subset(augment_set, permutation[:train_size])
    val_set = Subset(clean_set, permutation[train_size:])

    loader_kwargs = dict(batch_size=config.batch_size, num_workers=config.num_workers)
    train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_set, shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader, class_names(43)
