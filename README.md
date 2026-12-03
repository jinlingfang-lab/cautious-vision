# cautious-vision

A small PyTorch image classifier that knows when it should not answer.

Most vision demos report one accuracy number and stop. This one starts there and
then asks the questions that decide whether a model is usable: how fast does
accuracy fall when the camera is bad? does it refuse to guess when it is unsure?
are its probabilities honest? what is it wrong about, and how often?

Four things are built on top of a 0.55M-parameter CNN:

- **Robustness** — accuracy under noise, blur, low light, low contrast and
  downsampling, the conditions a real camera actually produces.
- **Selective prediction** — a confidence threshold fitted on validation data,
  so the model can decline instead of guessing. One fixed threshold, no
  re-tuning per condition.
- **Calibration** — a temperature fitted on validation data, because "confident"
  and "correct" are different claims.
- **A transfer check** — the same model and training code on GTSRB, 43 classes of
  real German road signs, to see whether any of this survives contact with
  real-world images.

Planned next: an active-learning annotation helper, and a pre-check that rejects
photographs too poor for any classifier to read.

## CIFAR-10 baseline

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

### Calibration comes first

Raw softmax is overconfident, so a single temperature is fitted on the
validation split before any threshold is chosen:

| | CIFAR-10 | GTSRB |
| --- | --- | --- |
| Temperature | 1.15 | 2.20 |
| Validation ECE, before → after | 0.0245 → **0.0094** | 0.0135 → **0.0090** |
| Validation NLL, before → after | 0.4032 → 0.3983 | 0.1550 → 0.0955 |

Calibration halves the gap between "confidence 0.8" and "right 80% of the time".
It does **not** make the model better at deciding what to reject: dividing
logits by a constant is a monotone transform, so the ranking of inputs by
confidence is unchanged and the risk-coverage curve is identical. Calibration
changes what the number means, not which inputs get declined. Anyone claiming a
calibrated softmax fixes selective prediction is measuring the wrong thing.

### CIFAR-10 (threshold 0.5331)

| Condition | Overall acc | Coverage | Accuracy on answered |
| --- | --- | --- | --- |
| clean | 86.06% | 89.9% | **90.75%** |
| gaussian noise, sd = 0.02 | 83.43% | 87.8% | 89.08% |
| gaussian noise, sd = 0.05 | 64.31% | 78.2% | 73.07% |
| gaussian noise, sd = 0.10 | 32.62% | 70.8% | 36.07% |
| gaussian blur | 50.53% | 69.8% | 60.75% |
| brightness x0.6 | 83.44% | 86.5% | 89.60% |
| contrast x0.5 | 75.74% | 81.8% | 83.86% |
| downsample to 16x16 | 41.15% | 64.6% | **50.65%** |

![Selective, CIFAR-10](assets/selective_cifar10.png)

### GTSRB (threshold 0.9597)

| Condition | Overall acc | Coverage | Accuracy on answered |
| --- | --- | --- | --- |
| clean | 98.35% | 85.3% | 99.94% |
| gaussian noise, sd = 0.02 | 91.58% | 64.9% | 99.94% |
| gaussian noise, sd = 0.05 | 69.21% | 28.5% | 100.00% |
| gaussian noise, sd = 0.10 | 41.37% | **3.7%** | 100.00% |
| gaussian blur | 96.30% | 77.2% | 99.96% |
| brightness x0.6 | 87.91% | 55.7% | 99.76% |
| contrast x0.5 | 95.72% | 73.5% | 99.97% |
| downsample to 16x16 | 93.33% | 65.7% | 99.96% |

![Selective, GTSRB](assets/selective_gtsrb.png)

On GTSRB the intended behaviour shows up clearly: as noise grows the model
answers less and less — down to 5% coverage under strong noise — while accuracy
on the few answers it does give stays above 99.7%. It stops talking instead of
starting to guess.

### What this does not fix

On CIFAR-10 the reject option buys a real margin (+4.7 points at 90% coverage on
clean data, +9.5 on 16x16 inputs), but under heavy corruption the model is still
confidently wrong: at noise sd = 0.10 it answers 70.8% of the inputs and only
36.1% of those are right. Calibrated confidence does not rescue this, for the
reason above — the failures are not low-confidence, they are high-confidence and
wrong. Fixing that needs a signal the model does not currently have: deep
ensembles, an explicit out-of-distribution detector, or inputs the model was
trained to be uncertain about. Not implemented here.

A second honest detail: the GTSRB threshold was set for 90% coverage on the
validation tracks, but achieves 85.3% on the test signs. Different signs, not
just different frames, so a small coverage drop is expected; it is reported
rather than tuned away.

### Try it on one image

```powershell
python predict.py D:/ai-data/gtsrb/gtsrb/GTSRB/Final_Test/Images/00000.ppm --dataset gtsrb --checkpoint outputs-gtsrb/best.pt
python predict.py my_photo.jpg --dataset cifar10
```

`predict.py` reads the temperature and threshold that `selective.py` fitted, so
the decision matches the tables above. Exit code 0 means accepted, 2 means
declined. A degradation of the same CIFAR image flips the decision:

```
image      outputs/cifar_sample.png
top predictions:
  cat            0.9385
  dog            0.0556
decision   ACCEPT  cat (confidence 0.9385 >= 0.5331)

image      outputs/cifar_sample_degraded.png
top predictions:
  cat            0.3989
  ship           0.2838
decision   DECLINE (confidence 0.3989 < 0.5331) -- best guess was cat
```

## Does active learning actually save labels?

Labelling is the expensive part of a vision project, so the obvious idea is to
let the model choose what to label next instead of picking at random.
`active_learning.py` compares three strategies under identical budgets: random
selection, predictive entropy (label the most uncertain), and core-set (k-means
over the feature space, label one image per cluster so the batch cannot be ten
copies of the same confusing picture).

Protocol: start from 2,000 random labelled images, add 1,000 per round for five
rounds, 8 epochs per round, retraining from the previous weights (warm start —
cheaper than from-scratch, applied to all arms). Test accuracy after each round:

| Labelled | random | entropy | core-set |
| --- | --- | --- | --- |
| 2,000 | 42.4 ± 1.6 | 43.3 ± 1.8 | 41.8 ± 2.8 |
| 3,000 | 54.5 ± 2.2 | 54.4 ± 0.8 | 52.7 ± 2.5 |
| 4,000 | 60.9 ± 1.6 | 55.7 ± 5.0 | 60.9 ± 2.6 |
| 5,000 | 64.6 ± 2.0 | 66.3 ± 0.5 | 64.8 ± 1.8 |
| 6,000 | 69.4 ± 1.2 | 67.4 ± 3.4 | 68.8 ± 0.8 |
| 7,000 | 70.2 ± 0.6 | 70.7 ± 3.1 | 71.7 ± 1.6 |

![Active learning](assets/active_learning_cifar10.png)

Mean ± standard deviation over three seeds. As a control, the same run on GTSRB
with one seed: entropy selection reached 50.3% at 2,000 labels where random
reached 71.4%, a gap far larger than any of the CIFAR differences.

**No strategy separates from random by more than about one standard
deviation.** Entropy wins at two budgets and loses at two; core-set wins at
7,000 and loses at 2,000. Tellingly, the *spread across seeds* (±1 to ±5 points)
is larger than the gap between any two strategies — which is the honest answer:
at this scale, who you label matters less than how many you label.

That is a useful negative result rather than a failure. It means the practical
advice for a project like this is to spend the labelling budget randomly and put
the saved effort into evaluation, and it explains why published active-learning
gains rarely reproduce on small CNNs: the effect is real but small, and it is
easy to select a single seed that shows it.

Why the differences are small:

- Uncertainty sampling gravitates to outliers and mislabeled-looking images.
  With a small model early on, "most uncertain" is closer to "weirdest" than to
  "most informative", and a 1,000-image batch of weird images distorts the next
  round. Core-set avoids that but spends budget on images the model already
  handles, so it trades one waste for another.
- GTSRB is heavily imbalanced (150 to 1,440 images per class); a control run with
  one seed put entropy at 50.3% against 71.4% for random at 2,000 labels, which
  is the outlier problem with the volume turned up.
- Batches are large (1,000 at a time). Active learning is usually reported with
  batches in the tens; at this batch size the selection signal is diluted before
  it reaches training.

The harness is the deliverable: swap in margin sampling, class-balanced selection
or a different budget schedule and the comparison reruns unchanged. The relative
finding stands for this setup — a small CNN, a 4% to 14% labelling budget, warm
started rounds — which is exactly where someone deciding whether to build a
labelling pipeline would start.

## Project structure

```
cautious-vision/
├── main.py            # CLI entry point (train / evaluate)
├── analyze.py         # CLI entry point (robustness / efficiency / error analysis)
├── selective.py       # CLI entry point (confidence threshold, coverage vs accuracy)
├── predict.py         # classify one image, accept or decline it
├── active_learning.py # does uncertainty-based label selection beat random?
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

Active learning — whether uncertainty-based label selection beats random
labelling under an identical budget:

```powershell
python active_learning.py --dataset cifar10 --data-dir D:/ai-data/cifar10
python active_learning.py --dataset gtsrb --data-dir D:/ai-data/gtsrb --output-dir outputs-gtsrb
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
