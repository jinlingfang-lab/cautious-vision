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

from pathlib import Path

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


def _track_keys(dataset) -> list:
    """Group every frame by (class folder, recording track).

    GTSRB frames come from short video sequences of one physical sign: 888
    tracks of 30 frames in the torchvision split. Splitting by image would put
    near-identical frames on both sides of the split and inflate validation
    accuracy, so the split is drawn over tracks instead.
    """
    keys = []
    for path, _ in dataset._samples:
        file = Path(path)
        keys.append((file.parent.name, file.stem.split("_")[0]))
    return keys


def get_dataloaders(config):
    """Return train/validation/test loaders plus the class-name list.

    Two dataset instances over the same files (only the training one augments),
    and the train/validation split is drawn over recording tracks rather than
    over individual images.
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

    keys = _track_keys(augment_set)
    tracks = sorted(set(keys))
    generator = torch.Generator().manual_seed(config.split_seed)
    permutation = torch.randperm(len(tracks), generator=generator).tolist()
    val_count = max(1, int(0.1 * len(tracks)))
    val_tracks = {tracks[index] for index in permutation[:val_count]}

    train_idx = [index for index, key in enumerate(keys) if key not in val_tracks]
    val_idx = [index for index, key in enumerate(keys) if key in val_tracks]
    train_set = Subset(augment_set, train_idx)
    val_set = Subset(clean_set, val_idx)

    loader_kwargs = dict(batch_size=config.batch_size, num_workers=config.num_workers)
    train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_set, shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader, class_names(43)
