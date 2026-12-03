"""Plotting helpers for training curves, predictions, and confusion matrix."""

import matplotlib

matplotlib.use("Agg")  # Render to files without needing a GUI window.
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data import CIFAR10_MEAN, CIFAR10_STD


def plot_training_curves(history, save_path):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="validation")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["train_acc"] for h in history], label="train")
    axes[1].plot(epochs, [h["val_acc"] for h in history], label="validation")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_predictions(model, loader, classes, device, save_path, num_images=16):
    """Show a grid of test images with true vs. predicted labels."""
    model.eval()
    images, labels = next(iter(loader))
    images, labels = images.to(device), labels.to(device)
    with torch.no_grad():
        preds = model(images).argmax(dim=1)

    images = images[:num_images].cpu()
    labels = labels[:num_images].cpu()
    preds = preds[:num_images].cpu()

    # Undo normalization so the images look right to a human eye.
    mean = torch.tensor(CIFAR10_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(1, 3, 1, 1)
    images = (images * std + mean).clamp(0, 1).permute(0, 2, 3, 1).numpy()

    grid = int(num_images**0.5)
    fig, axes = plt.subplots(grid, grid, figsize=(8, 8))
    for ax, img, true, pred in zip(axes.flat, images, labels, preds):
        ax.imshow(img)
        ax.set_title(f"true: {classes[true]}\npred: {classes[pred]}", fontsize=8)
        ax.axis("off")
        for spine in ax.spines.values():
            spine.set_color("green" if true == pred else "red")
            spine.set_linewidth(2)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm, classes, save_path):
    """Plot a normalized confusion matrix."""
    cm = cm.astype("float") / cm.sum(axis=1, keepdims=True).clip(min=1e-9)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    ax.set_xticks(np.arange(len(classes)), labels=classes, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(classes)), labels=classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Normalized confusion matrix")

    for i in range(len(classes)):
        for j in range(len(classes)):
            value = cm[i, j]
            color = "white" if value > 0.55 else "black"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=color, fontsize=8)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

