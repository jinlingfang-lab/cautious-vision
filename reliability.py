"""Reliability evaluation under distribution shift: single model vs deep ensemble.

Evaluates single calibrated/uncalibrated models and a deep ensemble across clean
data and 10 synthetic corruptions x 5 severities, reporting accuracy, ECE,
AURC, failure-detection AUROC, and selective coverage/accepted accuracy.

Usage:
    python reliability.py --dataset cifar10 --data-dir D:/ai-data/cifar10 \
        --ens-dir outputs-ens/cifar10 --output-dir outputs-ens/cifar10
    python reliability.py --dataset gtsrb --data-dir D:/ai-data/gtsrb \
        --ens-dir outputs-ens/gtsrb --output-dir outputs-ens/gtsrb
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.config import Config, get_device
from src.corruptions import CORRUPTIONS
from src.datasets import get_dataloaders, to_normalized, to_pixel
from src.engine import load_checkpoint
from src.metrics import (
    apply_threshold,
    aurc,
    confidence,
    expected_calibration_error,
    failure_auroc,
    fit_temperature,
    threshold_for_coverage,
)
from src.model import build_model


METRICS = (
    "accuracy",
    "ece",
    "aurc",
    "failure_auroc",
    "coverage",
    "accepted_accuracy",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate reliability under corruptions.")
    parser.add_argument("--dataset", choices=["cifar10", "gtsrb"], required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--checkpoints", nargs="+", default=None)
    parser.add_argument("--ens-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--coverage", type=float, default=0.90)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def resolve_checkpoints(args: argparse.Namespace) -> list[Path]:
    if args.checkpoints:
        paths = [Path(p) for p in args.checkpoints]
    elif args.ens_dir:
        paths = sorted(Path(args.ens_dir).glob("seed*/best.pt"))
    else:
        raise ValueError("Provide either --checkpoints or --ens-dir")
    if not paths:
        raise FileNotFoundError("No ensemble checkpoints found")
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
    return paths


def load_members(paths: list[Path], num_classes: int, device: torch.device):
    models = []
    for path in paths:
        state = load_checkpoint(str(path), device)
        model = build_model(num_classes=num_classes).to(device)
        model.load_state_dict(state["model_state_dict"])
        model.eval()
        models.append(model)
    return models


@torch.no_grad()
def forward_loader(model: torch.nn.Module, loader, device: torch.device):
    logits_all = []
    labels_all = []
    for images, labels in loader:
        logits_all.append(model(images.to(device)).cpu())
        labels_all.append(labels)
    return torch.cat(logits_all), torch.cat(labels_all)


@torch.no_grad()
def forward_tensor(
    model: torch.nn.Module, x_norm: torch.Tensor, batch_size: int, device: torch.device
) -> torch.Tensor:
    logits_all = []
    for start in range(0, len(x_norm), batch_size):
        batch = x_norm[start : start + batch_size].to(device)
        logits_all.append(model(batch).cpu())
    return torch.cat(logits_all)


def cache_test_pixels(loader, dataset: str):
    pixels_all = []
    labels_all = []
    for images, labels in loader:
        pixels_all.append(to_pixel(images, dataset).clamp(0.0, 1.0))
        labels_all.append(labels)
    return torch.cat(pixels_all), torch.cat(labels_all)


def corrupt_pixels(
    clean_pixels: torch.Tensor, name: str, severity: int, seed: int, chunk_size: int = 1024
) -> torch.Tensor:
    if severity == 0:
        return clean_pixels
    fn = CORRUPTIONS[name]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    chunks = []
    for start in range(0, len(clean_pixels), chunk_size):
        chunk = clean_pixels[start : start + chunk_size]
        chunks.append(fn(chunk, severity, generator))
    return torch.cat(chunks, dim=0)


def evaluate_probs(
    probs: torch.Tensor, labels: torch.Tensor, threshold: float
) -> dict[str, float]:
    conf, pred = probs.max(dim=1)
    correct = (pred == labels).float()
    cov, acc_accept = apply_threshold(conf, correct, threshold)
    return {
        "accuracy": float(correct.mean().item()),
        "ece": float(expected_calibration_error(conf, correct)),
        "aurc": float(aurc(conf, correct)),
        "failure_auroc": float(failure_auroc(conf, correct)),
        "coverage": float(cov),
        "accepted_accuracy": float(acc_accept),
    }


def summarize_members(records: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    summary = {}
    for metric in METRICS:
        vals = [r[metric] for r in records if not math.isnan(r[metric])]
        if not vals:
            summary[metric] = {"mean": float("nan"), "std": float("nan")}
        else:
            arr = np.array(vals, dtype=np.float64)
            std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            summary[metric] = {"mean": float(arr.mean()), "std": std}
    return summary


def plot_reliability_curves(conditions: list[dict], dataset: str, save_path: Path) -> None:
    severities = list(range(6))
    by_sev = {s: [] for s in severities}
    for row in conditions:
        by_sev[row["severity"]].append(row)

    def series(group: str, metric: str):
        means = []
        stds = []
        for s in severities:
            rows = by_sev[s]
            if group == "ensemble":
                vals = [r["ensemble"][metric] for r in rows if not math.isnan(r["ensemble"][metric])]
                means.append(float(np.mean(vals)) if vals else float("nan"))
                stds.append(0.0)
            else:
                vals = [
                    r[group][metric]["mean"]
                    for r in rows
                    if not math.isnan(r[group][metric]["mean"])
                ]
                svals = [
                    r[group][metric]["std"]
                    for r in rows
                    if not math.isnan(r[group][metric]["std"])
                ]
                means.append(float(np.mean(vals)) if vals else float("nan"))
                stds.append(float(np.mean(svals)) if svals else 0.0)
        return np.array(means), np.array(stds)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    # 1. Accuracy
    ax = axes[0, 0]
    m_ts, s_ts = series("single_ts", "accuracy")
    m_ens, _ = series("ensemble", "accuracy")
    ax.plot(severities, m_ts * 100, marker="o", color="#4a6fa5", label="single (mean ± std)")
    ax.fill_between(severities, (m_ts - s_ts) * 100, (m_ts + s_ts) * 100, color="#4a6fa5", alpha=0.2)
    ax.plot(severities, m_ens * 100, marker="s", color="#d1495b", label="ensemble (5x)")
    ax.set_title("Accuracy vs shift severity")
    ax.set_ylabel("accuracy (%)")
    ax.set_xlabel("severity (0 = clean)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # 2. ECE
    ax = axes[0, 1]
    m_raw, _ = series("single_raw", "ece")
    m_ts, s_ts = series("single_ts", "ece")
    m_ens, _ = series("ensemble", "ece")
    ax.plot(severities, m_raw, marker="^", linestyle="--", color="#8d99ae", label="single raw")
    ax.plot(severities, m_ts, marker="o", color="#4a6fa5", label="single + temp scaling")
    ax.fill_between(severities, np.maximum(0.0, m_ts - s_ts), m_ts + s_ts, color="#4a6fa5", alpha=0.2)
    ax.plot(severities, m_ens, marker="s", color="#d1495b", label="ensemble (5x)")
    ax.set_title("Calibration error (ECE, lower is better)")
    ax.set_ylabel("ECE")
    ax.set_xlabel("severity (0 = clean)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # 3. AURC
    ax = axes[1, 0]
    m_ts, s_ts = series("single_ts", "aurc")
    m_ens, _ = series("ensemble", "aurc")
    ax.plot(severities, m_ts, marker="o", color="#4a6fa5", label="single + temp scaling")
    ax.fill_between(severities, np.maximum(0.0, m_ts - s_ts), m_ts + s_ts, color="#4a6fa5", alpha=0.2)
    ax.plot(severities, m_ens, marker="s", color="#d1495b", label="ensemble (5x)")
    ax.set_title("AURC (lower is better)")
    ax.set_ylabel("AURC")
    ax.set_xlabel("severity (0 = clean)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # 4. Failure AUROC
    ax = axes[1, 1]
    m_ts, s_ts = series("single_ts", "failure_auroc")
    m_ens, _ = series("ensemble", "failure_auroc")
    ax.plot(severities, m_ts, marker="o", color="#4a6fa5", label="single + temp scaling")
    ax.fill_between(severities, m_ts - s_ts, np.minimum(1.0, m_ts + s_ts), color="#4a6fa5", alpha=0.2)
    ax.plot(severities, m_ens, marker="s", color="#d1495b", label="ensemble (5x)")
    ax.set_title("Failure-detection AUROC (higher is better)")
    ax.set_ylabel("AUROC")
    ax.set_xlabel("severity (0 = clean)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(f"Reliability under distribution shift ({dataset.upper()})", fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_corruption_heatmap(conditions: list[dict], dataset: str, save_path: Path) -> None:
    names = list(CORRUPTIONS.keys())
    severities = [1, 2, 3, 4, 5]
    grid = np.zeros((len(names), len(severities)), dtype=np.float64)
    lookup = {(r["corruption"], r["severity"]): r["single_ts"]["accuracy"]["mean"] * 100 for r in conditions}
    for i, name in enumerate(names):
        for j, sev in enumerate(severities):
            grid[i, j] = lookup[(name, sev)]

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    im = ax.imshow(grid, cmap="YlGnBu", vmin=0.0, vmax=100.0)
    ax.figure.colorbar(im, ax=ax, label="accuracy (%)")
    ax.set_xticks(np.arange(len(severities)), labels=[f"sev {s}" for s in severities])
    ax.set_yticks(np.arange(len(names)), labels=names)
    ax.set_title(f"Single-model mean accuracy by corruption ({dataset.upper()})")

    for i in range(len(names)):
        for j in range(len(severities)):
            val = grid[i, j]
            color = "white" if val > 60 else "black"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", color=color, fontsize=8)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    ckpt_paths = resolve_checkpoints(args)

    _, val_loader, test_loader, classes = get_dataloaders(
        Config(dataset=args.dataset, data_dir=args.data_dir, batch_size=args.batch_size)
    )
    models = load_members(ckpt_paths, num_classes=len(classes), device=device)
    print(f"device={device} dataset={args.dataset} members={len(models)}")

    # 1. Fit per-member temperatures and thresholds on clean validation set.
    val_logits = []
    val_labels = None
    for model in models:
        logits, labels = forward_loader(model, val_loader, device)
        val_logits.append(logits)
        val_labels = labels

    temperatures = [fit_temperature(logits, val_labels) for logits in val_logits]
    thresholds_raw = []
    thresholds_ts = []
    for logits, temp in zip(val_logits, temperatures):
        conf_raw, _ = confidence(logits, 1.0)
        conf_ts, _ = confidence(logits, temp)
        thresholds_raw.append(threshold_for_coverage(conf_raw, args.coverage))
        thresholds_ts.append(threshold_for_coverage(conf_ts, args.coverage))

    val_ens_probs = torch.stack(
        [(logits / temp).softmax(dim=1) for logits, temp in zip(val_logits, temperatures)],
        dim=0,
    ).mean(dim=0)
    val_ens_conf, _ = val_ens_probs.max(dim=1)
    ens_threshold = threshold_for_coverage(val_ens_conf, args.coverage)

    print("temperatures:", [round(t, 4) for t in temperatures])
    print("thresholds_ts:", [round(t, 4) for t in thresholds_ts], "ens:", round(ens_threshold, 4))

    # 2. Cache clean test images in pixel space once.
    clean_test_pixels, test_labels = cache_test_pixels(test_loader, args.dataset)

    schedule = [("clean", 0, 0)]
    for idx, name in enumerate(CORRUPTIONS.keys()):
        for severity in range(1, 6):
            schedule.append((name, severity, 1000 * idx + severity))

    conditions = []
    member_clean_acc = None
    for name, severity, seed in schedule:
        x_pixels = corrupt_pixels(clean_test_pixels, name, severity, seed)
        x_norm = to_normalized(x_pixels, args.dataset)

        raw_records = []
        ts_records = []
        ens_probs_sum = None
        for m, model in enumerate(models):
            logits = forward_tensor(model, x_norm, args.batch_size, device)
            probs_raw = logits.softmax(dim=1)
            probs_ts = (logits / temperatures[m]).softmax(dim=1)
            raw_records.append(evaluate_probs(probs_raw, test_labels, thresholds_raw[m]))
            ts_records.append(evaluate_probs(probs_ts, test_labels, thresholds_ts[m]))
            ens_probs_sum = probs_ts if ens_probs_sum is None else (ens_probs_sum + probs_ts)

        ens_probs = ens_probs_sum / len(models)
        ens_record = evaluate_probs(ens_probs, test_labels, ens_threshold)
        if severity == 0:
            member_clean_acc = [r["accuracy"] for r in ts_records]

        conditions.append(
            {
                "corruption": name,
                "severity": severity,
                "single_raw": summarize_members(raw_records),
                "single_ts": summarize_members(ts_records),
                "ensemble": ens_record,
            }
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": args.dataset,
        "target_coverage": args.coverage,
        "members": [str(p) for p in ckpt_paths],
        "temperatures": temperatures,
        "thresholds_raw": thresholds_raw,
        "thresholds": thresholds_ts,
        "ensemble_threshold": ens_threshold,
        "member_clean_acc": member_clean_acc,
        "conditions": conditions,
    }
    with open(output_dir / "reliability.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    rel_fig = output_dir / f"reliability_{args.dataset}.png"
    heat_fig = output_dir / f"corruption_heatmap_{args.dataset}.png"
    plot_reliability_curves(conditions, args.dataset, rel_fig)
    plot_corruption_heatmap(conditions, args.dataset, heat_fig)

    acc_arr = np.array(member_clean_acc, dtype=np.float64)
    acc_std = float(acc_arr.std(ddof=1)) if len(acc_arr) > 1 else 0.0
    print(
        f"\nclean member accs: {[round(a * 100, 2) for a in member_clean_acc]} "
        f"(mean {acc_arr.mean() * 100:.2f}% ± {acc_std * 100:.2f}%)"
    )

    print("\n== Summary across severities (mean over 10 corruptions) ==")
    print("sev | acc(1x->ens)   | ece(raw->ts->ens)      | aurc(1x->ens)    | auroc(1x->ens)   | cov(1x->ens)   | acc_kept(1x->ens)")
    for s in range(6):
        rows = [r for r in conditions if r["severity"] == s]
        m = lambda grp, k: float(np.nanmean([r[grp][k]["mean"] if grp != "ensemble" else r[grp][k] for r in rows]))
        print(
            f" {s}  | {m('single_ts','accuracy'):.3f}->{m('ensemble','accuracy'):.3f} | "
            f"{m('single_raw','ece'):.4f}->{m('single_ts','ece'):.4f}->{m('ensemble','ece'):.4f} | "
            f"{m('single_ts','aurc'):.4f}->{m('ensemble','aurc'):.4f} | "
            f"{m('single_ts','failure_auroc'):.4f}->{m('ensemble','failure_auroc'):.4f} | "
            f"{m('single_ts','coverage'):.3f}->{m('ensemble','coverage'):.3f} | "
            f"{m('single_ts','accepted_accuracy'):.3f}->{m('ensemble','accepted_accuracy'):.3f}"
        )

    noise5 = next(
        (r for r in conditions if r["corruption"] == "gaussian_noise" and r["severity"] == 5),
        None,
    )
    if noise5 is not None:
        s1 = noise5["single_ts"]
        se = noise5["ensemble"]
        print("\n== gaussian_noise severity 5 ==")
        print(
            f"single_ts : acc={s1['accuracy']['mean']:.4f}±{s1['accuracy']['std']:.4f} "
            f"cov={s1['coverage']['mean']:.3f} acc_kept={s1['accepted_accuracy']['mean']:.4f} "
            f"ece={s1['ece']['mean']:.4f} aurc={s1['aurc']['mean']:.4f} auroc={s1['failure_auroc']['mean']:.4f}"
        )
        print(
            f"ensemble  : acc={se['accuracy']:.4f} "
            f"cov={se['coverage']:.3f} acc_kept={se['accepted_accuracy']:.4f} "
            f"ece={se['ece']:.4f} aurc={se['aurc']:.4f} auroc={se['failure_auroc']:.4f}"
        )

    print(f"\nsaved {output_dir / 'reliability.json'}, {rel_fig}, {heat_fig}")


if __name__ == "__main__":
    main()
