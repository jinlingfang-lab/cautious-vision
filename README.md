# CIFAR-10 Image Classification with PyTorch

A complete, end-to-end PyTorch project that trains a small convolutional
neural network to classify CIFAR-10 images into 10 categories. It is designed
as a reusable template covering data loading, augmentation, training,
validation, evaluation, and visualization with a clean project layout.

## Results

After 20 epochs (~5 minutes on an NVIDIA RTX 4060 Laptop GPU):

| Metric | Value |
| --- | --- |
| Test accuracy | **86.1%** |
| Best validation accuracy | 86.2% |
| Trainable parameters | 551,466 |

### Training curves

![Training curves](assets/training_curves.png)

### Confusion matrix

![Confusion matrix](assets/confusion_matrix.png)

### Sample predictions

![Sample predictions](assets/sample_predictions.png)

The model struggles most with visually similar classes (cat vs. dog vs.
bird), while well-separated classes such as ship, truck, and automobile reach
90%+ accuracy. Validation and test accuracy land within 0.2 points of each
other, which is what we expect once both splits are scored the same way.

## Project structure

```
cifar10-pytorch/
├── main.py            # CLI entry point (train / evaluate)
├── src/
│   ├── config.py      # hyperparameters, seed, device selection
│   ├── data.py        # CIFAR-10 loading + augmentation
│   ├── model.py       # CNN architecture
│   ├── engine.py      # train/validation loops, checkpointing
│   └── visualize.py   # curves, confusion matrix, sample predictions
├── assets/            # figures shown in this README (committed)
├── outputs/           # checkpoints + generated figures (gitignored)
├── requirements.txt
└── .gitignore
```

## Setup

Requires Python 3.10 or newer.

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install PyTorch. For a GPU (CUDA) build:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

For CPU only:

```powershell
pip install torch torchvision
```

Then install the remaining dependencies:

```powershell
pip install -r requirements.txt
```

## Usage

Train (downloads CIFAR-10 on the first run):

```powershell
python main.py --mode train --data-dir data --epochs 20
```

Evaluate the best checkpoint on the held-out test set:

```powershell
python main.py --mode evaluate --data-dir data
```

Useful options: `--batch-size`, `--epochs`, `--lr`, `--weight-decay`,
`--num-workers`, and `--device` (`auto`, `cuda`, or `cpu`).

## How it works

- **Data**: CIFAR-10 is normalized using the dataset mean and standard
  deviation. Training images are randomly cropped and flipped for
  augmentation, and 10% of the official training set is held out for
  validation so hyperparameters are never tuned against the test set.
  Validation uses a separate dataset instance over the same files and the same
  index split, so validation images are only normalized — the random crop and
  flip are never applied to them.
- **Model**: a VGG-style CNN with three conv blocks
  (Conv -> BatchNorm -> ReLU -> MaxPool) and a small classifier head, totaling
  about 0.55M parameters.
- **Training**: AdamW with weight decay and a cosine learning-rate schedule.
  The checkpoint with the best validation accuracy is saved to
  `outputs/best.pt`.
- **Evaluation**: final numbers are reported on the untouched test set with
  per-class accuracy and a confusion matrix.

## Extending this template

- Swap in a larger backbone (for example `torchvision.models.resnet18`) and
  compare the results.
- Add mixed-precision training with `torch.cuda.amp` for faster training.
- Add TensorBoard logging for richer experiment tracking.
- Reuse the same layout for another dataset by replacing `src/data.py` and
  adjusting `num_classes`.

## Notes

CIFAR-10 is downloaded from the University of Toronto by default, which can be
slow in some regions. If that happens, download `cifar-10-python.tar.gz` from a
faster mirror and extract it under your `--data-dir` so that a
`cifar-10-batches-py/` folder exists there; torchvision will then skip the
download.
