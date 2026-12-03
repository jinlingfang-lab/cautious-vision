"""Active learning: label fewer images for the same accuracy.

Labelling is the expensive part of a vision project. Instead of labelling a
random subset, the model can point at the images it is least sure about, so each
label buys more information. This script measures whether that actually helps,
against a random-selection baseline with the same budget.

Protocol (deliberately conservative):

1. Start from a small random seed of labelled images.
2. Score the rest by predictive entropy, take the most uncertain ones, "label"
   them (the labels exist, so this is simulated), add them to the pool.
3. Retrain from the previous weights (warm start) for a few epochs, then measure
   test accuracy.
4. Repeat, and run a random-selection arm with identical budgets and seeds.

Warm starting is not the textbook protocol (which retrains from scratch every
round); it is used here because it makes five rounds affordable on one laptop.
Both arms get the same treatment, so the comparison stays fair, but the absolute
numbers are lower than a from-scratch run would give.

Usage:
    python active_learning.py --dataset cifar10 --data-dir D:/ai-data/cifar10
    python active_learning.py --dataset gtsrb --data-dir D:/ai-data/gtsrb
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from src.config import get_device
from src.data import CIFAR10_MEAN, CIFAR10_STD, get_transforms
from src.model import build_model


def build_pool(dataset: str, data_dir: str):
    """Return (pool, test_set, class_names, test_transform) without augmentation."""
    if dataset == "gtsrb":
        from src.gtsrb import MEAN, STD, class_names, get_transforms as gtsrb_transforms

        pool = datasets.GTSRB(
            root=data_dir, split="train", download=True, transform=None
        )
        test_set = datasets.GTSRB(
            root=data_dir, split="test", download=True,
            transform=gtsrb_transforms(train=False),
        )
        return pool, test_set, class_names(43), gtsrb_transforms, MEAN, STD

    pool = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=None
    )
    test_set = datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=get_transforms(False)
    )
    return (
        pool,
        test_set,
        list(pool.classes),
        get_transforms,
        CIFAR10_MEAN,
        CIFAR10_STD,
    )


class Labelled(torch.utils.data.Dataset):
    """Pool indices plus the training transform, applied on the fly."""

    def __init__(self, pool, indices, transform):
        self.pool = pool
        self.indices = list(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        image, label = self.pool[self.indices[position]]
        image = image.convert("RGB")
        return self.transform(image), label


def entropy_of(model, pool, indices, transform, device, batch_size=512):
    """Predictive entropy for each index; higher means less certain."""
    dataset = Labelled(pool, indices, transform)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=0)
    entropies = []
    with torch.no_grad():
        for images, _ in loader:
            logits = model(images.to(device))
            probabilities = logits.softmax(dim=1)
            entropies.append(
                -(probabilities * (probabilities + 1e-12).log()).sum(dim=1).cpu()
            )
    return torch.cat(entropies)


def penultimate_features(model, pool, indices, transform, device, batch_size=512):
    """The 128-d vector just before the classification layer, per image."""
    captured = {}

    def hook(_module, inputs, _output):
        captured["x"] = inputs[0].detach()

    handle = model.classifier[-1].register_forward_hook(hook)
    dataset = Labelled(pool, indices, transform)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=0)
    features = []
    model.eval()
    with torch.no_grad():
        for images, _ in loader:
            model(images.to(device))
            features.append(captured["x"].cpu())
    handle.remove()
    return torch.cat(features)


def coreset_batch(model, pool, indices, transform, device, k, iterations=10):
    """k-means over feature space, take the point nearest each centroid.

    This buys coverage rather than difficulty: the batch cannot be ten copies of
    the same confusing image.
    """
    features = penultimate_features(model, pool, indices, transform, device)
    features = F.normalize(features, dim=1).to(device)
    k = min(k, len(features))
    generator = torch.Generator(device="cpu").manual_seed(0)
    seed_positions = torch.randperm(len(features), generator=generator)[:k]
    centers = features[seed_positions].clone()
    for _ in range(iterations):
        distance = torch.cdist(features, centers)
        assignment = distance.argmin(dim=1)
        sums = torch.zeros_like(centers)
        counts = torch.zeros(k, device=features.device)
        sums.index_add_(0, assignment, features)
        counts.index_add_(0, assignment, torch.ones_like(assignment, dtype=features.dtype))
        centers = sums / counts.clamp(min=1).unsqueeze(1)
    distance = torch.cdist(features, centers)
    nearest = torch.unique(distance.argmin(dim=0)).tolist()
    if len(nearest) < k:
        chosen = set(nearest)
        filler = [i for i in range(len(features)) if i not in chosen]
        perm = torch.randperm(len(filler), generator=generator).tolist()
        nearest = nearest + [filler[i] for i in perm[: k - len(nearest)]]
    return [indices[i] for i in nearest]


def train_round(model, pool, labelled, transform, device, epochs, batch_size, lr):
    dataset = Labelled(pool, labelled, transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    for _ in range(epochs):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()


def evaluate(model, loader, device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            prediction = model(images.to(device)).argmax(dim=1).cpu()
            correct += prediction.eq(labels).sum().item()
            total += labels.size(0)
    return correct / total


def run_arm(
    strategy, pool, test_loader, num_classes, transforms, device, args, seed: int
):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(pool), generator=generator).tolist()
    labelled = order[: args.seed_size]
    unlabelled = order[args.seed_size :]

    model = build_model(num_classes=num_classes).to(device)
    train_transform = transforms(train=True)

    history = []
    for round_index in range(args.rounds + 1):
        if round_index > 0:
            if strategy == "entropy":
                scores = entropy_of(model, pool, unlabelled, transforms(train=False), device)
                take = torch.topk(scores, k=args.add_per_round).indices.tolist()
                picked = [unlabelled[i] for i in take]
            elif strategy == "coreset":
                picked = coreset_batch(
                    model,
                    pool,
                    unlabelled,
                    transforms(train=False),
                    device,
                    args.add_per_round,
                )
            else:
                perm = torch.randperm(len(unlabelled), generator=generator).tolist()
                picked = [unlabelled[i] for i in perm[: args.add_per_round]]
            picked_set = set(picked)
            unlabelled = [i for i in unlabelled if i not in picked_set]
            labelled.extend(picked)

        train_round(
            model,
            pool,
            labelled,
            train_transform,
            device,
            args.epochs_per_round,
            args.batch_size,
            args.lr,
        )
        accuracy = evaluate(model, test_loader, device)
        history.append({"labels": len(labelled), "test_accuracy": accuracy})
        print(
            f"  {strategy:<9} labels {len(labelled):>6}  test accuracy {accuracy:.4f}"
        )

    return history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Active learning vs random labelling.")
    parser.add_argument("--dataset", choices=["cifar10", "gtsrb"], default="cifar10")
    parser.add_argument("--data-dir", type=str, default="D:/ai-data/cifar10")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--seed-size", type=int, default=2000)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--add-per-round", type=int, default=1000)
    parser.add_argument("--epochs-per-round", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--strategies", type=str, default="random,entropy")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    pool, test_set, classes, transforms, _, _ = build_pool(args.dataset, args.data_dir)
    test_loader = DataLoader(test_set, batch_size=256, num_workers=0)
    print(
        f"device {device}  dataset {args.dataset}  pool {len(pool)}  "
        f"test {len(test_set)}  seeds {args.seeds}"
    )

    runs = {}
    for strategy in [s.strip() for s in args.strategies.split(",") if s.strip()]:
        runs[strategy] = []
        for seed in range(args.seeds):
            print(f"== {strategy}  seed {seed} ==")
            runs[strategy].append(
                run_arm(
                    strategy, pool, test_loader, len(classes), transforms, device, args, seed
                )
            )

    summary = {}
    for strategy, histories in runs.items():
        points = []
        for index in range(len(histories[0])):
            accuracies = [history[index]["test_accuracy"] for history in histories]
            mean = sum(accuracies) / len(accuracies)
            spread = (sum((a - mean) ** 2 for a in accuracies) / len(accuracies)) ** 0.5
            points.append(
                {"labels": histories[0][index]["labels"], "mean": mean, "std": spread}
            )
        summary[strategy] = points
        for point in points:
            print(
                f"  {strategy:<8} labels {point['labels']:>6}  "
                f"accuracy {point['mean']:.4f} +/- {point['std']:.4f}"
            )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "active_learning.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "dataset": args.dataset,
                "protocol": {
                    "seed_size": args.seed_size,
                    "rounds": args.rounds,
                    "add_per_round": args.add_per_round,
                    "epochs_per_round": args.epochs_per_round,
                    "seeds": args.seeds,
                    "warm_start": True,
                },
                "summary": summary,
                "runs": runs,
            },
            handle,
            indent=2,
        )

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    palette = {"random": "#a5b4c2", "entropy": "#2f4858", "coreset": "#c0714a"}
    for strategy, points in summary.items():
        colour = palette.get(strategy, "#666666")
        xs = [p["labels"] for p in points]
        means = [p["mean"] * 100 for p in points]
        spread = [p["std"] * 100 for p in points]
        ax.plot(xs, means, marker="o", color=colour, label=strategy)
        ax.fill_between(
            xs,
            [m - s for m, s in zip(means, spread)],
            [m + s for m, s in zip(means, spread)],
            color=colour,
            alpha=0.18,
            linewidth=0,
        )
    ax.set_xlabel("labelled images")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title(
        f"Active learning vs random labelling ({args.dataset}, {args.seeds} seeds)"
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "active_learning.png", dpi=150)
    print(f"saved {output_dir / 'active_learning.json'} and active_learning.png")


if __name__ == "__main__":
    main()
