"""Command-line entry point: train or evaluate the CIFAR-10 classifier."""

import argparse
import json
from pathlib import Path

import torch

from src.config import Config, get_device, set_seed
from src.data import get_dataloaders
from src.engine import (
    evaluate_loader,
    load_checkpoint,
    train,
)
from src.model import build_model
from src.visualize import (
    plot_confusion_matrix,
    plot_predictions,
    plot_training_curves,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a CNN on CIFAR-10."
    )
    parser.add_argument("--mode", choices=["train", "evaluate"], default="train")
    parser.add_argument("--dataset", choices=["cifar10", "gtsrb"], default="cifar10")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--checkpoint", type=str, default="outputs/best.pt")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    return Config(
        dataset=args.dataset,
        data_dir=args.data_dir,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=args.device,
        output_dir=args.output_dir,
    )


def get_loaders(config: Config):
    """Pick the dataset loader. Both return (train, val, test, class names)."""
    if config.dataset == "gtsrb":
        from src.gtsrb import get_dataloaders as get_gtsrb_dataloaders

        return get_gtsrb_dataloaders(config)
    return get_dataloaders(config)


def run_train(args: argparse.Namespace, device: torch.device) -> None:
    config = build_config(args)
    train_loader, val_loader, _, classes = get_loaders(config)
    config.num_classes = len(classes)

    model = build_model(num_classes=config.num_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device}")
    print(f"Trainable parameters: {n_params:,}")

    history, _ = train(config, model, train_loader, val_loader, device)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_training_curves(history, output_dir / "training_curves.png")
    with open(output_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"Saved training curves and history to {output_dir}")


def run_evaluate(args: argparse.Namespace, device: torch.device) -> None:
    config = build_config(args)
    _, _, test_loader, classes = get_loaders(config)
    config.num_classes = len(classes)

    checkpoint = load_checkpoint(args.checkpoint, device)
    model = build_model(num_classes=config.num_classes).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    criterion = torch.nn.CrossEntropyLoss()
    test_loss, test_acc, preds, labels = evaluate_loader(
        model, test_loader, criterion, device
    )
    print(f"Test loss {test_loss:.4f} | Test accuracy {test_acc:.4f}")

    # Per-class accuracy, to spot which categories the model confuses.
    per_class = {}
    for i, name in enumerate(classes):
        mask = labels == i
        if mask.sum().item() > 0:
            per_class[name] = (preds[mask] == i).float().mean().item()
    print("\nPer-class accuracy:")
    for name, acc in sorted(per_class.items(), key=lambda kv: kv[1]):
        print(f"  {name:<10} {acc:.4f}")

    # Build the confusion matrix.
    cm = torch.zeros(config.num_classes, config.num_classes, dtype=torch.long)
    for true, pred in zip(labels.tolist(), preds.tolist()):
        cm[true, pred] += 1

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(cm.numpy(), classes, output_dir / "confusion_matrix.png")
    plot_predictions(model, test_loader, classes, device, output_dir / "sample_predictions.png")
    print(f"Saved confusion matrix and sample predictions to {output_dir}")


def main() -> None:
    args = parse_args()
    set_seed(42)
    device = get_device(args.device)

    if args.mode == "train":
        run_train(args, device)
    else:
        run_evaluate(args, device)


if __name__ == "__main__":
    main()
