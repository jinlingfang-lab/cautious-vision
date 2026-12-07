"""Evaluation beyond a single accuracy number.

Three questions this answers, all against the held-out test set:

1. Robustness -- how much accuracy survives when the image is degraded the way
   a real camera pipeline degrades it (noise, blur, low light, low contrast,
   low resolution).
2. Efficiency -- how big and how fast is the model, which is what decides
   whether it can run on a robot or a car's onboard unit.
3. Errors -- which class pairs it confuses, with the actual misclassified
   images, so the confusion matrix can be explained rather than just printed.

Usage:
    python analyze.py --mode robustness --data-dir D:/ai-data/cifar10
    python analyze.py --mode efficiency
    python analyze.py --mode errors --data-dir D:/ai-data/cifar10
    python analyze.py --mode all --data-dir D:/ai-data/cifar10
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.config import Config, get_device
from src.datasets import get_dataloaders, to_normalized, to_pixel
from src.engine import load_checkpoint
from src.model import build_model

# Each entry is (name, human-readable description used in plots and README).
DEGRADATIONS = [
    ("clean", "original"),
    ("noise_0.02", "gaussian noise sd=0.02"),
    ("noise_0.05", "gaussian noise sd=0.05"),
    ("noise_0.10", "gaussian noise sd=0.10"),
    ("blur", "gaussian blur k=3 sd=1.0"),
    ("dark", "brightness x0.6"),
    ("contrast", "contrast x0.5"),
    ("down16", "downsample to 16x16"),
]

def gaussian_blur(x: torch.Tensor, size: int = 3, sigma: float = 1.0) -> torch.Tensor:
    """Blur a single normalized image tensor without adding a dependency."""
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
    weights = torch.exp(-(coords**2) / (2.0 * sigma**2))
    weights = weights / weights.sum()
    kernel = torch.outer(weights, weights).view(1, 1, size, size).repeat(3, 1, 1, 1)
    out = F.conv2d(x.unsqueeze(0), kernel, padding=size // 2, groups=3)
    return out.squeeze(0)


def degrade(x: torch.Tensor, kind: str, dataset: str = "cifar10") -> torch.Tensor:
    """Apply one degradation to a normalized CHW image tensor.

    Photometric degradations (noise, brightness, contrast) are applied in
    [0, 1] pixel space so their magnitudes mean something physical, then
    normalized again. Blur and downsampling are linear and commute with the
    per-channel normalization, so they can stay in normalized space.
    """
    if kind == "clean":
        return x
    if kind.startswith("noise_"):
        sd = float(kind.split("_")[1])
        pixels = (to_pixel(x, dataset) + sd * torch.randn_like(x)).clamp(0, 1)
        return to_normalized(pixels, dataset)
    if kind == "blur":
        return gaussian_blur(x)
    if kind == "dark":
        return to_normalized((to_pixel(x, dataset) * 0.6).clamp(0, 1), dataset)
    if kind == "contrast":
        pixels = to_pixel(x, dataset)
        mean = pixels.mean(dim=(1, 2), keepdim=True)
        return to_normalized(((pixels - mean) * 0.5 + mean).clamp(0, 1), dataset)
    if kind == "down16":
        small = F.interpolate(
            x.unsqueeze(0), size=(16, 16), mode="bilinear", align_corners=False
        )
        return F.interpolate(
            small, size=(32, 32), mode="bilinear", align_corners=False
        ).squeeze(0)
    raise ValueError("unknown degradation: " + kind)


class Degraded(Dataset):
    """Wrap the test set and degrade each image on the fly."""

    def __init__(self, base: Dataset, kind: str, dataset: str = "cifar10"):
        self.base = base
        self.kind = kind
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        image, label = self.base[index]
        return degrade(image, self.kind, self.dataset), label


def build_test_set(dataset: str, data_dir: str, batch_size: int = 256):
    _, _, test_loader, classes = get_dataloaders(
        Config(dataset=dataset, data_dir=data_dir, batch_size=batch_size)
    )
    return test_loader.dataset, classes


def accuracy(model, loader, device) -> float:
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)
    return correct / total


def load_model(checkpoint: str, device, dataset: str = None):
    state = load_checkpoint(checkpoint, device)
    cfg = state.get("config", {})
    resolved_dataset = dataset or cfg.get("dataset", "cifar10")
    num_classes = cfg.get("num_classes", 43 if resolved_dataset == "gtsrb" else 10)
    model = build_model(num_classes=num_classes)
    model.load_state_dict(state["model_state_dict"])
    model.to(device)
    model.eval()
    return model, resolved_dataset


def run_robustness(args, device) -> None:
    model, dataset = load_model(args.checkpoint, device, args.dataset)
    test_set, _ = build_test_set(dataset, args.data_dir, args.batch_size)

    results = []
    for kind, description in DEGRADATIONS:
        dataset_view = Degraded(test_set, kind, dataset=dataset)
        loader = DataLoader(dataset_view, batch_size=args.batch_size, num_workers=0)
        acc = accuracy(model, loader, device)
        results.append({"kind": kind, "description": description, "accuracy": acc})
        print(f"{kind:<12} {description:<24} acc={acc:.4f}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "robustness.json", "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    names = [r["kind"] for r in results]
    scores = [r["accuracy"] * 100 for r in results]
    baseline = scores[0]

    fig, ax = plt.subplots(figsize=(9, 4.2))
    bars = ax.bar(names, scores, color="#4a6fa5")
    bars[0].set_color("#2f4858")
    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.6,
            f"{score:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.axhline(baseline, color="#999999", linestyle="--", linewidth=1)
    ax.set_ylabel("test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Accuracy under image degradations (dashed line = clean)")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output_dir / "robustness.png", dpi=150)
    plt.close(fig)
    print(f"saved {output_dir / 'robustness.json'} and robustness.png")


def run_efficiency(args, device) -> None:
    model, _ = load_model(args.checkpoint, device, args.dataset)
    n_params = sum(p.numel() for p in model.parameters())
    size_mb = n_params * 4 / (1024**2)

    def time_forward(batch: int, iters: int, warmup: int) -> float:
        x = torch.randn(batch, 3, 32, 32, device=device)
        with torch.no_grad():
            for _ in range(warmup):
                model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for _ in range(iters):
                model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        return elapsed

    batch_one = time_forward(batch=1, iters=200, warmup=20)
    latency_ms = batch_one / 200 * 1000

    throughput_seconds = time_forward(batch=128, iters=20, warmup=5)
    throughput = 128 * 20 / throughput_seconds

    peak_mb = None
    if device.type == "cuda":
        x = torch.randn(128, 3, 32, 32, device=device)
        with torch.no_grad():
            model(x)
        peak_mb = torch.cuda.max_memory_allocated() / (1024**2)

    report = {
        "device": str(device),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "parameters": n_params,
        "fp32_size_mb": round(size_mb, 2),
        "latency_ms_batch1": round(latency_ms, 3),
        "throughput_img_per_s_batch128": round(throughput, 1),
        "peak_gpu_mem_mb_batch128": None if peak_mb is None else round(peak_mb, 1),
    }
    for key, value in report.items():
        print(f"{key:<30} {value}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "efficiency.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(f"saved {output_dir / 'efficiency.json'}")


def collect_predictions(model, loader, device):
    preds_all = []
    labels_all = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            preds = model(images).argmax(dim=1).cpu()
            preds_all.append(preds)
            labels_all.append(labels)
    return torch.cat(preds_all), torch.cat(labels_all)


def denormalize(image: torch.Tensor, dataset: str = "cifar10") -> torch.Tensor:
    return to_pixel(image, dataset).clamp(0, 1)


def run_errors(args, device) -> None:
    model, dataset = load_model(args.checkpoint, device, args.dataset)
    test_set, classes = build_test_set(dataset, args.data_dir, args.batch_size)
    loader = DataLoader(test_set, batch_size=args.batch_size, num_workers=0)

    preds, labels = collect_predictions(model, loader, device)
    n = len(classes)

    counts = torch.zeros(n, n, dtype=torch.long)
    for true, pred in zip(labels.tolist(), preds.tolist()):
        counts[true, pred] += 1

    pairs = []
    for i in range(n):
        for j in range(n):
            if i != j and counts[i, j] > 0:
                pairs.append(
                    {
                        "true": classes[i],
                        "predicted": classes[j],
                        "count": int(counts[i, j]),
                        "share_of_class": round(
                            int(counts[i, j]) / int(counts[i].sum()), 4
                        ),
                    }
                )
    pairs.sort(key=lambda item: item["count"], reverse=True)
    top = pairs[:5]

    print("top confusions:")
    for item in top:
        print(
            f"  {item['true']:<11} -> {item['predicted']:<11} "
            f"{item['count']:>5} ({item['share_of_class'] * 100:.1f}% of that class)"
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "error_pairs.json", "w", encoding="utf-8") as handle:
        json.dump({"top_pairs": top, "all_pairs": pairs}, handle, indent=2)

    # One figure per confusing pair, showing the images that were got wrong.
    # Reuse the predictions already collected instead of re-running the model
    # one image at a time.
    for rank, item in enumerate(top[:3], start=1):
        true_idx = classes.index(item["true"])
        pred_idx = classes.index(item["predicted"])
        indices = [
            i
            for i in range(len(labels))
            if labels[i].item() == true_idx and preds[i].item() == pred_idx
        ][:8]
        shown = [test_set[i][0] for i in indices]

        fig, axes = plt.subplots(1, 8, figsize=(11, 1.8))
        for ax, image in zip(axes, shown):
            ax.imshow(denormalize(image, dataset).permute(1, 2, 0).numpy())
            ax.axis("off")
        fig.suptitle(
            f"{rank}. true={item['true']}  predicted={item['predicted']}  "
            f"({item['count']} of {counts[true_idx].sum()} images)",
            fontsize=10,
        )
        fig.tight_layout()
        name = f"errors_{item['true']}_{item['predicted']}.png".replace(" ", "_")
        fig.savefig(output_dir / name, dpi=150)
        plt.close(fig)
        print(f"saved {output_dir / name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extra evaluation for the classifier.")
    parser.add_argument(
        "--mode",
        choices=["robustness", "efficiency", "errors", "all"],
        default="all",
    )
    parser.add_argument(
        "--dataset", choices=["cifar10", "gtsrb"], default=None
    )
    parser.add_argument("--data-dir", type=str, default="D:/ai-data/cifar10")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--checkpoint", type=str, default="outputs/best.pt")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(0)
    device = get_device(args.device)
    print(f"device: {device}")

    if args.mode in ("robustness", "all"):
        print("\n== robustness ==")
        run_robustness(args, device)
    if args.mode in ("efficiency", "all"):
        print("\n== efficiency ==")
        run_efficiency(args, device)
    if args.mode in ("errors", "all"):
        print("\n== error analysis ==")
        run_errors(args, device)


if __name__ == "__main__":
    main()
