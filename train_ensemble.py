"""Train a deep ensemble of CNN members with different initialization seeds."""

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ensemble members sequentially.")
    parser.add_argument("--dataset", choices=["cifar10", "gtsrb"], required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--out-root", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_root)

    for seed in args.seeds:
        out_dir = out_root / f"seed{seed}"
        checkpoint = out_dir / "best.pt"
        if checkpoint.exists():
            print(f"[skip] {checkpoint} already exists")
            continue

        print(f"[train] dataset={args.dataset} seed={seed} -> {out_dir}")
        subprocess.run(
            [
                sys.executable,
                "main.py",
                "--mode",
                "train",
                "--dataset",
                args.dataset,
                "--data-dir",
                args.data_dir,
                "--epochs",
                str(args.epochs),
                "--seed",
                str(seed),
                "--output-dir",
                str(out_dir),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
