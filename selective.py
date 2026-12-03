"""Selective prediction: let the model refuse to answer when it is unsure.

A classifier that is wrong 2% of the time is fine on a benchmark and useless in
a car, because the 2% is not announced. Selective prediction adds a second
output: confidence. Inputs below a threshold are rejected ("cannot tell, send to
a human") instead of being guessed.

The threshold is chosen on the validation split at a target coverage, so the
test split stays untouched. Two things are reported for every input condition:

- coverage      -- what share of inputs the model was willing to answer
- accepted acc  -- accuracy on exactly those inputs

Raw softmax is overconfident, so the confidence is first calibrated with a
single temperature fitted on the validation split (temperature scaling). The
report shows the calibration numbers before and after, because "the model is
confident" and "the model is right" are different claims.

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
import torch.nn.functional as F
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


def collect_logits(model, loader, device):
    """Return raw logits and labels; everything else is computed from these."""
    logits_all = []
    labels_all = []
    with torch.no_grad():
        for images, labels in loader:
            logits_all.append(model(images.to(device)).cpu())
            labels_all.append(labels)
    return torch.cat(logits_all), torch.cat(labels_all)


def confidence(logits, temperature: float = 1.0):
    probabilities = (logits / temperature).softmax(dim=1)
    conf, prediction = probabilities.max(dim=1)
    return conf, prediction


def expected_calibration_error(conf, correct, bins: int = 15) -> float:
    """Average gap between predicted confidence and observed accuracy."""
    edges = torch.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        if index == 0:
            mask = (conf >= lower) & (conf <= upper)
        else:
            mask = (conf > lower) & (conf <= upper)
        if mask.sum() == 0:
            continue
        weight = mask.float().mean()
        gap = (conf[mask].mean() - correct[mask].mean()).abs()
        error += (weight * gap).item()
    return error


def fit_temperature(logits, labels) -> float:
    """Single scalar T minimising validation NLL; the standard cheap calibration."""
    log_temperature = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=100)

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_temperature.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.exp().item())


def risk_coverage(conf, correct):
    order = torch.argsort(conf, descending=True)
    sorted_correct = correct[order]
    running = torch.cumsum(sorted_correct, 0) / torch.arange(
        1, len(sorted_correct) + 1
    )
    coverage = torch.arange(1, len(sorted_correct) + 1) / len(sorted_correct)
    return coverage.numpy(), running.numpy()


def threshold_for_coverage(conf, coverage: float) -> float:
    count = max(1, int(coverage * len(conf)))
    return torch.sort(conf, descending=True).values[count - 1].item()


def apply_threshold(conf, correct, threshold: float):
    kept = conf >= threshold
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

    # 1. Calibration is fitted on validation data only.
    val_logits, val_labels = collect_logits(model, val_loader, device)
    temperature = fit_temperature(val_logits, val_labels)

    val_conf_raw, val_pred_raw = confidence(val_logits, 1.0)
    val_conf_cal, val_pred_cal = confidence(val_logits, temperature)
    val_correct_raw = (val_pred_raw == val_labels).float()
    val_correct_cal = (val_pred_cal == val_labels).float()

    nll_raw = F.cross_entropy(val_logits, val_labels).item()
    nll_cal = F.cross_entropy(val_logits / temperature, val_labels).item()
    ece_raw = expected_calibration_error(val_conf_raw, val_correct_raw)
    ece_cal = expected_calibration_error(val_conf_cal, val_correct_cal)

    print(f"temperature: {temperature:.4f}")
    print(f"validation NLL   {nll_raw:.4f} -> {nll_cal:.4f}")
    print(f"validation ECE   {ece_raw:.4f} -> {ece_cal:.4f}")

    # 2. Threshold from calibrated validation confidence, then frozen.
    threshold = threshold_for_coverage(val_conf_cal, args.coverage)
    val_coverage, val_accepted = apply_threshold(
        val_conf_cal, val_correct_cal, threshold
    )
    print(
        f"threshold {threshold:.4f} -> validation coverage {val_coverage:.1%}, "
        f"accepted accuracy {val_accepted:.4f}"
    )

    test_set = test_loader.dataset
    rows = []
    for kind, description in DEGRADATIONS:
        dataset = Degraded(test_set, kind)
        loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=0)
        logits, labels = collect_logits(model, loader, device)
        conf, prediction = confidence(logits, temperature)
        correct = (prediction == labels).float()
        coverage, accepted = apply_threshold(conf, correct, threshold)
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

    clean_logits, clean_labels = collect_logits(model, test_loader, device)
    clean_conf, clean_pred = confidence(clean_logits, temperature)
    clean_correct = (clean_pred == clean_labels).float()
    coverage_curve, accuracy_curve = risk_coverage(clean_conf, clean_correct)

    raw_conf, raw_pred = confidence(clean_logits, 1.0)
    raw_correct = (raw_pred == clean_labels).float()
    raw_coverage, raw_accuracy = risk_coverage(raw_conf, raw_correct)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "selective.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "dataset": args.dataset,
                "target_coverage": args.coverage,
                "temperature": temperature,
                "threshold": threshold,
                "validation": {
                    "nll_raw": nll_raw,
                    "nll_calibrated": nll_cal,
                    "ece_raw": ece_raw,
                    "ece_calibrated": ece_cal,
                    "coverage": val_coverage,
                    "accepted_accuracy": val_accepted,
                },
                "test": rows,
            },
            handle,
            indent=2,
        )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    axes[0].plot(
        coverage_curve, (1 - accuracy_curve) * 100, color="#2f4858", label="calibrated"
    )
    axes[0].plot(
        raw_coverage,
        (1 - raw_accuracy) * 100,
        color="#a5b4c2",
        linestyle="--",
        label="raw softmax",
    )
    axes[0].set_xlabel("coverage (share of inputs answered)")
    axes[0].set_ylabel("error rate on answered inputs (%)")
    axes[0].set_title("Risk-coverage on clean test data")
    axes[0].grid(alpha=0.3)
    axes[0].axvline(args.coverage, color="#999999", linestyle="--", linewidth=1)
    axes[0].legend(fontsize=8)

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
