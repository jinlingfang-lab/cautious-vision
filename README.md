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

## Beyond accuracy

One accuracy number says nothing about whether a model could run on a robot.
`analyze.py` answers three questions against the held-out test set; every
number below is reproducible with it.

### Robustness

Test accuracy when the input is degraded the way a real camera pipeline
degrades it. Noise, brightness and contrast are applied in [0, 1] pixel space,
then normalized again; blur and downsampling are linear and applied on the
normalized tensor.

| Condition | Test accuracy |
| --- | --- |
| clean | 86.1% |
| gaussian noise, sd = 0.02 | 83.4% |
| gaussian noise, sd = 0.05 | 64.6% |
| gaussian noise, sd = 0.10 | 32.8% |
| gaussian blur, kernel 3, sd = 1.0 | 50.5% |
| brightness x0.6 | 83.4% |
| contrast x0.5 | 75.7% |
| downsample to 16x16 | 41.1% |

![Robustness](assets/robustness.png)

The model tolerates mild sensor noise and a darker exposure, but collapses once
high-frequency detail is destroyed — blur, heavy downsampling, or strong noise.
That is exactly the failure mode of a camera looking at something far away, in
rain, or through a compressed video stream, and it is the reason augmentation
is the first thing to fix in the next project.

### Efficiency

| Metric | Value |
| --- | --- |
| Parameters | 551,466 |
| FP32 weights | 2.1 MB |
| Latency, batch 1 | 1.34 ms / image |
| Throughput, batch 128 | 37,702 images / s |
| Peak GPU memory, batch 128 | 44.7 MB |

Measured on an NVIDIA RTX 4060 Laptop GPU with torch 2.11.0+cu128. The weights
fit in a couple of megabytes, so deployment size is not the constraint —
robustness is.

### Where the errors are

| True | Predicted | Count | Share of that class |
| --- | --- | --- | --- |
| cat | dog | 134 | 13.4% |
| dog | cat | 95 | 9.5% |
| bird | deer | 56 | 5.6% |
| cat | bird | 52 | 5.2% |
| horse | dog | 45 | 4.5% |

![Cats predicted as dogs](assets/errors_cat_dog.png)

Most of these are genuinely hard 32x32 crops: a small animal, heavy motion
blur, or a body shape that reads as the other species. The model never confuses
an animal with a vehicle — its errors stay inside visually similar families,
which is the expected failure mode at this model size.

## Real-world check: German traffic signs (GTSRB)

CIFAR-10 is a toy dataset. The same network, the same training code and the
same hyperparameters were then pointed at GTSRB: 43 classes of real German road
signs, 26,640 training and 12,630 test images, already cropped to the sign.
Only the loader changed. Images are resized to 32x32, and augmentation switched
to rotation, small translation and colour jitter -- flipping a sign can turn a
legal meaning into a different one.

| | CIFAR-10 | GTSRB |
| --- | --- | --- |
| Classes | 10 | 43 |
| Test accuracy | 86.1% | **98.4%** |
| Trainable parameters | 551,466 | 555,723 |

For context, the original 2011 benchmark put human performance at 98.84% and
the best CNN at 99.46% on this test set
([benchmark repository](https://github.com/houbensebastian/GermanTrafficSignBenchmarks)).
So 98.4% is roughly human level for GTSRB. That means the task is easy, not
that the model can drive: every image is already cropped to a single sign.

### The split has to be by track, not by image

GTSRB frames come from short video sequences of one physical sign — 888 tracks
of 30 frames each. Splitting randomly over images puts near-identical frames on
both sides of the split, and validation accuracy jumps to 100% with a loss of
1e-4. That number measures memorisation of the recording, not recognition.

The split here is therefore drawn over tracks: 800 tracks for training, 88 for
validation, zero overlap. Validation now peaks at 98.33% instead of 100%, and
the test number moved only slightly, from 98.26% to 98.35% — which is the
useful part: the leak was inflating the validation score, not the test score.

### Where it still fails

| Imbalance | |
| --- | --- |
| Per-class training images | 150 to 1,440 |
| Correlation, class size vs per-class accuracy | 0.14 |

Class size explains only a little of the error. The weakest class is 21 at
78.9% — 19 of its 90 test images are wrong — and those misses go almost
entirely to class 11 (17) and class 31 (2). The examples below are
underexposed, blurred, or only a few pixels wide: at 32x32 the pictogram inside
a triangular sign is barely resolvable, which is the same high-frequency
failure the robustness table shows above.

![GTSRB failures](assets/gtsrb_failures_class21.png)

Reproduce:

```powershell
python main.py --mode train --dataset gtsrb --data-dir D:/ai-data/gtsrb --epochs 15 --output-dir outputs-gtsrb
python main.py --mode evaluate --dataset gtsrb --data-dir D:/ai-data/gtsrb --checkpoint outputs-gtsrb/best.pt --output-dir outputs-gtsrb
```

## Refusing to answer (selective prediction)

A classifier that is wrong 2% of the time is fine on a benchmark and useless in
a car, because the 2% is never announced. `selective.py` adds a second output:
confidence. Inputs below a threshold are rejected — "cannot tell, ask a human" —
instead of being guessed.

The threshold is chosen on the **validation split at 90% coverage** and then
frozen. Nothing is re-tuned per input condition, which is the point: if the
mechanism works, coverage should fall on its own when input quality drops.

### CIFAR-10 (threshold 0.5689)

| Condition | Overall acc | Coverage | Accuracy on answered |
| --- | --- | --- | --- |
| clean | 86.06% | 90.0% | **90.68%** |
| gaussian noise, sd = 0.02 | 83.52% | 88.4% | 88.79% |
| gaussian noise, sd = 0.05 | 64.82% | 78.4% | 73.38% |
| gaussian noise, sd = 0.10 | 32.78% | 73.1% | 35.43% |
| gaussian blur | 50.53% | 70.6% | 60.39% |
| brightness x0.6 | 83.44% | 86.7% | 89.57% |
| contrast x0.5 | 75.74% | 82.4% | 83.62% |
| downsample to 16x16 | 41.15% | 66.3% | **49.99%** |

![Selective, CIFAR-10](assets/selective_cifar10.png)

### GTSRB (threshold 0.9998)

| Condition | Overall acc | Coverage | Accuracy on answered |
| --- | --- | --- | --- |
| clean | 98.35% | 85.3% | 99.94% |
| gaussian noise, sd = 0.02 | 91.83% | 66.4% | 99.94% |
| gaussian noise, sd = 0.05 | 69.61% | 31.0% | 100.00% |
| gaussian noise, sd = 0.10 | 41.77% | **5.0%** | 100.00% |
| gaussian blur | 96.30% | 77.2% | 99.96% |
| brightness x0.6 | 87.91% | 56.2% | 99.75% |
| contrast x0.5 | 95.72% | 74.4% | 99.97% |
| downsample to 16x16 | 93.33% | 65.8% | 99.95% |

![Selective, GTSRB](assets/selective_gtsrb.png)

On GTSRB the intended behaviour shows up clearly: as noise grows the model
answers less and less — down to 5% coverage under strong noise — while accuracy
on the few answers it does give stays above 99.7%. It stops talking instead of
starting to guess.

### What this does not fix

On CIFAR-10 the reject option buys a real margin (+4.6 points at 90% coverage on
clean data, +8.9 on 16x16 inputs), but under heavy corruption the model is still
confidently wrong: at noise sd = 0.10 it answers 73% of the inputs and only 35%
of those are right. Max-softmax is a weak uncertainty estimate once the input
distribution shifts. The standard fixes — temperature scaling, deep ensembles,
or an explicit out-of-distribution detector — are the obvious next step and are
not implemented here.

A second honest detail: the GTSRB threshold was set for 90% coverage on the
validation tracks, but achieves 85.3% on the test signs. Different signs, not
just different frames, so a small coverage drop is expected; it is reported
rather than tuned away.

## Project structure

```
cifar10-pytorch/
├── main.py            # CLI entry point (train / evaluate)
├── analyze.py         # CLI entry point (robustness / efficiency / error analysis)
├── selective.py       # CLI entry point (confidence threshold, coverage vs accuracy)
├── src/
│   ├── config.py      # hyperparameters, seed, device selection
│   ├── data.py        # CIFAR-10 loading + augmentation
│   ├── gtsrb.py       # GTSRB loading + augmentation (resized to 32x32)
│   ├── model.py       # CNN architecture
│   ├── engine.py      # train/validation loops, checkpointing
│   └── visualize.py   # curves, confusion matrix, sample predictions
├── assets/            # figures shown in this README (committed)
├── outputs/           # checkpoints + generated figures (gitignored)
├── run.cmd            # one-line entry points for Windows
├── Makefile           # the same targets for anything with make
├── requirements.txt   # pinned dependencies
├── LICENSE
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

`requirements.txt` is pinned to the versions the reported results were produced
with (torch 2.11.0, torchvision 0.26.0, and so on), so the numbers in this
README stay reproducible. Installing from that file alone gives the CPU build;
use the CUDA command above if you want the GPU.

## Quick start

Every step is also a one-line entry point:

```powershell
run.cmd train D:/ai-data/cifar10 20   # Windows, nothing to install
run.cmd evaluate D:/ai-data/cifar10
run.cmd analyze D:/ai-data/cifar10
run.cmd gtsrb D:/ai-data/gtsrb
```

The same targets exist in the `Makefile` if you have `make`:

```powershell
make train DATA_DIR=D:/ai-data/cifar10
make analyze DATA_DIR=D:/ai-data/cifar10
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

Robustness, efficiency and error analysis (works on the trained checkpoint):

```powershell
python analyze.py --mode all --data-dir data
python analyze.py --mode robustness --data-dir data
python analyze.py --mode efficiency
python analyze.py --mode errors --data-dir data
```

Selective prediction — how much accuracy the model can buy by refusing to answer
the least confident inputs:

```powershell
python selective.py --dataset cifar10 --data-dir D:/ai-data/cifar10 --checkpoint outputs/best.pt
python selective.py --dataset gtsrb --data-dir D:/ai-data/gtsrb --checkpoint outputs-gtsrb/best.pt --output-dir outputs-gtsrb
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

## License

MIT — see [LICENSE](LICENSE). Data sets keep their own terms: CIFAR-10 is
distributed for research use, GTSRB under its own benchmark terms.
