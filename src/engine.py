"""Training and evaluation loops, plus checkpoint save/load."""

from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="train", leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device):
    """Compute loss/accuracy on a loader and return predictions + labels."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)

        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())

    preds = torch.cat(all_preds)
    labels = torch.cat(all_labels)
    return running_loss / total, correct / total, preds, labels


def train(config, model, train_loader, val_loader, device):
    """Run the full training loop with a cosine learning-rate schedule."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs
    )

    history = []
    best_val_acc = 0.0

    for epoch in range(1, config.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc, _, _ = evaluate_loader(
            model, val_loader, criterion, device
        )
        scheduler.step()

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
            }
        )
        print(
            f"Epoch {epoch:02d}/{config.epochs:02d} | "
            f"train_loss {train_loss:.4f}  train_acc {train_acc:.4f} | "
            f"val_loss {val_loss:.4f}  val_acc {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(config, model, optimizer, epoch, history)

    print(f"Best validation accuracy: {best_val_acc:.4f}")
    return history, best_val_acc


def save_checkpoint(config, model, optimizer, epoch, history):
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "config": config.to_dict(),
            "history": history,
        },
        output_dir / "best.pt",
    )


def load_checkpoint(path: str, device: torch.device) -> dict:
    """Load a checkpoint dict saved by save_checkpoint."""
    # weights_only=False because the file mixes tensors with plain Python data.
    return torch.load(path, map_location=device, weights_only=False)

