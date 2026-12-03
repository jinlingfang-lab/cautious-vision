"""Classify one image, and say whether the model is confident enough to answer.

This is the usable end of the project: give it a picture, get a label, a
calibrated probability, and an accept/decline decision based on the threshold
that `selective.py` fitted on validation data.

Usage:
    python predict.py some_photo.jpg --dataset gtsrb --checkpoint outputs-gtsrb/best.pt
    python predict.py some_photo.jpg --dataset cifar10

Exit code is 0 when the answer is accepted and 2 when the model declines, so the
script can be used in a pipeline.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from src.config import get_device
from src.engine import load_checkpoint
from src.model import build_model

IMAGE_SIZE = 32


def dataset_settings(dataset: str):
    """Mean/std and class names must match what the checkpoint was trained with."""
    if dataset == "gtsrb":
        from src.gtsrb import class_names

        return (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), class_names(43)
    from src.data import CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD

    return CIFAR10_MEAN, CIFAR10_STD, list(CIFAR10_CLASSES)


def load_decision(output_dir: Path):
    """Reuse the temperature and threshold that selective.py fitted."""
    path = output_dir / "selective.json"
    if not path.exists():
        return 1.0, None
    with open(path, "r", encoding="utf-8") as handle:
        report = json.load(handle)
    return report.get("temperature", 1.0), report.get("threshold")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict one image with a reject option.")
    parser.add_argument("image", type=str, help="path to the image")
    parser.add_argument("--dataset", choices=["cifar10", "gtsrb"], default="cifar10")
    parser.add_argument("--checkpoint", type=str, default="outputs/best.pt")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir or ("outputs-gtsrb" if args.dataset == "gtsrb" else "outputs"))
    temperature, fitted_threshold = load_decision(output_dir)
    threshold = args.threshold if args.threshold is not None else fitted_threshold

    mean, std, classes = dataset_settings(args.dataset)
    device = get_device(args.device)

    checkpoint = load_checkpoint(args.checkpoint, device)
    model = build_model(num_classes=len(classes)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    preprocessing = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    image = Image.open(args.image).convert("RGB")
    batch = preprocessing(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(batch)
    probabilities = (logits / temperature).softmax(dim=1)[0]
    top = torch.topk(probabilities, k=min(args.topk, len(classes)))

    confidence = float(top.values[0].item())
    answer = classes[int(top.indices[0].item())]

    print(f"image      {args.image}")
    print(f"dataset    {args.dataset}   temperature {temperature:.4f}")
    print("top predictions:")
    for value, index in zip(top.values.tolist(), top.indices.tolist()):
        print(f"  {classes[int(index)]:<14} {value:.4f}")

    if threshold is None:
        print("decision   no threshold available (run selective.py first)")
        sys.exit(0)

    if confidence >= threshold:
        print(f"decision   ACCEPT  {answer} (confidence {confidence:.4f} >= {threshold:.4f})")
        sys.exit(0)

    print(
        f"decision   DECLINE (confidence {confidence:.4f} < {threshold:.4f}) "
        f"-- best guess was {answer}"
    )
    sys.exit(2)


if __name__ == "__main__":
    main()
