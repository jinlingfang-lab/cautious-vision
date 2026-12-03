"""Selective prediction: let the model refuse to answer when it is unsure.

A classifier that is wrong 2% of the time is fine on a benchmark and useless in
a car, because the 2% is not announced. Selective prediction adds a second
output: confidence. Inputs below a threshold are rejected ("cannot tell, send to
a human") instead of being guessed.

The threshold is chosen on the validation split at a target coverage, so the
test split stays untouched. Two things are reported for every input condition:

- coverage      -- what share of inputs the model was willing to answer
- accepted acc  -- accuracy on exactly those inputs

The interesting property is that no threshold is re-tuned per condition: one
threshold is fixed on clean validation data and then applied to degraded test
inputs. If the mechanism works, coverage should drop automatically on corrupt
input while accepted accuracy holds up.

Usage:
    python selective.py --dataset cifar10 --data-dir D:/ai-data/cifar10
    python selective.py --dataset gtsrb --data-dir D:/ai-data/gtsrb \
        --checkpoint outputs-gtsrb/best.pt --output-dir outputs-gtsrb
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from analyze import DEGRADATIONS, Degraded
from src.config import Config, get_device
from src.engine import load_checkpoint
from src.model import build_model


def build_loaders(dataset: str, data_dir: str, batch_size: int):
    config = Config(dataset=dataset, data_dir=data_dir, batch_size=batch_size)
    if dataset == "gtsrb":
        from src.gtsrb import get_dataloaders
    else:
        from src.data import get_dataloaders
    return get_dataloaders(config)


def collect_confidence(model, loader, device):
    """Return per-sample max-softmax confidence and whether the answer is right."""
    confidences = []
    corrects = []
    with torch.no_grad():
        for images, labels in loader:
            probabilities = model(images.to(device)).softmax(dim=1)
            confidence, prediction = probabilities.max(dim=1)
            confidences.append(confidence.cpu())
            corrects.append((prediction.cpu() == labels).float())
    return torch.cat(confidences), torch.cat(corrects)


def risk_coverage(confidence, correct):
    """Accuracy as a function of how much of the input the model accepts."""
    order = torch.argsort(confidence, descending=True)
    sorted_correct = correct[order]
    running = torch.cumsum(sorted_correct, 0) / torch.arange(
        1, len(sorted_correct) + 1
    )
    coverage = torch.arange(1, len(sorted_correct) + 1) / len(sorted_correct)
    return coverage.numpy(), running.numpy()


def threshold_for_coverage(confidence, coverage: float) -> float:
    """Pick the confidence cut-off that accepts `coverage` of the inputs."""
    count = max(1, int(coverage * len(confidence)))
    return torch.sort(confidence, descending=True).values[count - 1].item()


def apply_threshold(confidence, correct, threshold: float):
    kept = confidence >= threshold
    coverage = kept.float().mean().item()
    if kept.sum() == 0:
        return coverage, float("nan")
    return coverage, correct[kept].mean().item()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Selective prediction analysis.")
    parser.add_argument("--dataset", choices=["cifar10", "gtsrb"], default="cifar10")
    parser.add_argument("--data-dir", type=str, default="D:/ai-data/cifar10")
    parser.add_argument("--checkpoint", type=str, default="outputs/best.pt")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--coverage", type=float, default=0.90)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    print(f"device: {device}  dataset: {args.dataset}")

    _, val_loader, test_loader, classes = build_loaders(
        args.dataset, args.data_dir, args.batch_size
    )
    model = build_model(num_classes=len(classes)).to(device)
    model.load_state_dict(load_checkpoint(args.checkpoint, device)["model_state_dict"])
    model.eval()

    # Threshold is chosen on clean validation data only.
    val_confidence, val_correct = collect_confidence(model, val_loader, device)
    threshold = threshold_for_coverage(val_confidence, args.coverage)
    val_coverage, val_accepted = apply_threshold(val_confidence, val_correct, threshold)
    print(
        f"threshold {threshold:.4f} -> validation coverage {val_coverage:.1%}, "
        f"accepted accuracy {val_accepted:.4f}, overall {val_correct.mean():.4f}"
    )

    test_set = test_loader.dataset
    rows = []
    for kind, description in DEGRADATIONS:
        dataset = Degraded(test_set, kind)
        loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=0)
        confidence, correct = collect_confidence(model, loader, device)
        coverage, accepted = apply_threshold(confidence, correct, threshold)
        rows.append(
            {
                "kind": kind,
                "description": description,
                "overall_accuracy": correct.mean().item(),
                "coverage": coverage,
                "accepted_accuracy": accepted,
            }
        )
        print(
            f"{kind:<12} overall {correct.mean():.4f} | "
            f"coverage {coverage:6.1%} | accepted {accepted:.4f}"
        )

    clean_confidence, clean_correct = collect_confidence(model, test_loader, device)
    coverage_curve, accuracy_curve = risk_coverage(clean_confidence, clean_correct)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "selective.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "dataset": args.dataset,
                "target_coverage": args.coverage,
                "threshold": threshold,
                "validation": {
                    "coverage": val_coverage,
                    "accepted_accuracy": val_accepted,
                    "overall_accuracy": val_correct.mean().item(),
                },
                "test": rows,
            },
            handle,
            indent=2,
        )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    axes[0].plot(coverage_curve, (1 - accuracy_curve) * 100, color="#2f4858")
    axes[0].set_xlabel("coverage (share of inputs answered)")
    axes[0].set_ylabel("error rate on answered inputs (%)")
    axes[0].set_title("Risk-coverage on clean test data")
    axes[0].grid(alpha=0.3)
    axes[0].axvline(args.coverage, color="#999999", linestyle="--", linewidth=1)

    labels = [row["kind"] for row in rows]
    coverage_values = [row["coverage"] * 100 for row in rows]
    accepted_values = [row["accepted_accuracy"] * 100 for row in rows]
    positions = range(len(labels))
    axes[1].bar(
        [p - 0.2 for p in positions], coverage_values, width=0.4, label="coverage"
    )
    axes[1].bar(
        [p + 0.2 for p in positions],
        accepted_values,
        width=0.4,
        label="accuracy on answered",
    )
    axes[1].set_xticks(list(positions))
    axes[1].set_xticklabels(labels, rotation=20)
    axes[1].set_ylim(0, 105)
    axes[1].set_title(f"One fixed threshold (confidence >= {threshold:.4f})")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(output_dir / "selective.png", dpi=150)
    print(f"saved {output_dir / 'selective.json'} and selective.png")


if __name__ == "__main__":
    main()
