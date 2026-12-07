# cautious-vision

A small PyTorch image classifier built around one question: **can a perception model tell when its own predictions stop being trustworthy?**

Instead of reporting a single clean-test accuracy number, the project builds a three-step reliability pipeline on top of a 0.55M-parameter CNN, evaluated on CIFAR-10 and transferred to real German traffic signs (GTSRB):

1. **Measure failure boundaries** — quantify how accuracy degrades across camera and driving-scene corruptions (noise, blur, low light, low contrast, fog, rain, glare, JPEG compression, low resolution).
2. **Calibrate confidence** — fit temperature scaling on a clean validation split, then test whether that calibration holds under distribution shift.
3. **Abstain when uncertain** — freeze a single confidence threshold on validation data and measure how well single models and a 5-member deep ensemble avoid "confident errors" under shift.

## Baselines (single model vs. 5-seed ensemble)

Training the same 0.55M-parameter CNN from scratch (20 epochs on CIFAR-10, ~4 min/seed on an NVIDIA RTX 4060 Laptop GPU; 15 epochs on GTSRB):

| Dataset | Classes | Seed-42 checkpoint | 5 seeds (mean ± std) | 5-model ensemble | Trainable params |
| --- | --- | --- | --- | --- | --- |
| CIFAR-10 | 10 | 86.06% (val 86.22%) | **86.04% ± 0.42%** | **88.31%** | 551,466 |
| GTSRB | 43 | 98.35% (val 98.33%) | **98.15% ± 0.27%** | **98.86%** | 555,723 |

### CIFAR-10 baseline

![Training curves](assets/training_curves.png)
![Confusion matrix](assets/confusion_matrix.png)
![Sample predictions](assets/sample_predictions.png)

The model struggles most with visually similar classes (`cat` vs. `dog` vs. `bird`), while well-separated classes such as `ship`, `truck`, and `automobile` reach 90%+ accuracy.

## 1. Measuring failure boundaries

One clean accuracy number says nothing about whether a perception module is usable on a car or robot. `analyze.py` evaluates robustness, deployment efficiency, and top confusion pairs against the held-out test set.

### Robustness on CIFAR-10 and GTSRB

Photometric degradations (noise, brightness, contrast) are applied in `[0, 1]` pixel space using each dataset's normalization constants, then re-normalized; blur and downsampling are linear and applied directly.

| Condition | CIFAR-10 test acc | GTSRB test acc |
| --- | --- | --- |
| clean | 86.06% | 98.35% |
| gaussian noise, sd = 0.02 | 83.42% | 97.32% |
| gaussian noise, sd = 0.05 | 64.63% | 91.53% |
| gaussian noise, sd = 0.10 | 32.81% | 76.00% |
| gaussian blur, kernel 3, sd = 1.0 | 50.53% | 96.30% |
| brightness x0.6 | 83.44% | 97.61% |
| contrast x0.5 | 75.74% | 95.72% |
| downsample to 16x16 | 41.15% | 93.33% |

![CIFAR-10 robustness](assets/robustness.png)
![GTSRB robustness](assets/robustness_gtsrb.png)

On CIFAR-10, the model tolerates mild sensor noise and darker exposure, but collapses once high-frequency detail is destroyed (`16x16` downsampling: 41.15%, strong noise: 32.81%). On GTSRB, bold color-coded traffic sign silhouettes preserve higher accuracy (76.00% under sd = 0.10 noise, 93.33% at 16x16), though fine pictograms inside triangular signs remain vulnerable.

### Efficiency

| Metric | Value |
| --- | --- |
| Parameters (CIFAR-10 / GTSRB) | 551,466 / 555,723 |
| FP32 weights | 2.1 MB |
| Latency, batch 1 | 1.34 ms / image |
| Throughput, batch 128 | 37,702 images / s |
| Peak GPU memory, batch 128 | 44.7 MB |

Measured on an NVIDIA RTX 4060 Laptop GPU with PyTorch 2.11.0+cu128. Model size and latency are not the bottleneck at this scale — reliability under degraded inputs is.

### Where the errors are (CIFAR-10)

| True | Predicted | Count | Share of that class |
| --- | --- | --- | --- |
| cat | dog | 134 | 13.4% |
| dog | cat | 95 | 9.5% |
| bird | deer | 56 | 5.6% |
| cat | bird | 52 | 5.2% |
| horse | dog | 45 | 4.5% |

![Cats predicted as dogs](assets/errors_cat_dog.png)

Errors stay within visually similar families (animals vs. animals, never animals vs. vehicles).

## Real-world check: German traffic signs (GTSRB)

GTSRB contains 43 classes of real German road signs (26,640 training and 12,630 test images, cropped to the sign and resized to 32x32). Augmentation uses rotation, small translation, and mild color jitter — horizontal flips are excluded because flipping a road sign changes its legal meaning.

At **98.15% ± 0.27%** across 5 seeds (**98.35%** on seed 42, **98.86%** with a 5-model ensemble), the classifier is close to the reported human baseline (98.84%) on this cropped test set ([benchmark repository](https://github.com/houbensebastian/GermanTrafficSignBenchmarks)), though still below SOTA (~99.7%) and far from end-to-end driving perception because every input is already cropped to a single sign.

### The split has to be by track, not by image

GTSRB frames come from short video sequences of one physical sign (888 tracks of 30 frames each). Splitting randomly by image leaks near-identical frames across train and validation, inflating validation accuracy to 100% (loss `1e-4`). Splitting by recording track (800 train tracks, 88 validation tracks, zero overlap) keeps validation honest at **98.33%** (seed 42).

### Where GTSRB still fails

| Imbalance | Value |
| --- | --- |
| Per-class training images | 150 to 1,440 |
| Correlation, class size vs. per-class accuracy | 0.14 |

The weakest class is class 21 at 78.9% (19 of 90 test images misclassified into class 11 and class 31): underexposed, blurred, or tiny crops where the inner triangular pictogram disappears at 32x32.

![GTSRB failures](assets/gtsrb_failures_class21.png)

## 2. Calibrating confidence and abstaining

`selective.py` adds a second output: calibrated confidence. A single scalar temperature `T` is fitted on the clean validation split, and a confidence threshold targeting **90% validation coverage** is frozen before touching the test set.

### Clean validation calibration (seed 42)

| Metric | CIFAR-10 | GTSRB |
| --- | --- | --- |
| Temperature | 1.1524 | 2.1958 |
| Validation ECE, before → after | 0.0245 → **0.0094** | 0.0135 → **0.0090** |
| Validation NLL, before → after | 0.4032 → 0.3983 | 0.1550 → 0.0955 |
| Frozen threshold (90% val coverage) | 0.5331 | 0.9597 |

Temperature scaling aligns predicted probabilities with empirical accuracy on clean data, while leaving the risk-coverage ranking unchanged (dividing logits by a constant is monotonic).

### Selective prediction on CIFAR-10 (threshold 0.5331)

| Condition | Overall acc | Coverage | Accuracy on answered |
| --- | --- | --- | --- |
| clean | 86.06% | 89.9% | **90.75%** |
| gaussian noise, sd = 0.02 | 83.26% | 87.7% | 89.14% |
| gaussian noise, sd = 0.05 | 64.65% | 78.2% | 73.67% |
| gaussian noise, sd = 0.10 | 32.82% | 71.2% | **35.68%** |
| gaussian blur | 50.53% | 69.8% | 60.75% |
| brightness x0.6 | 83.44% | 86.5% | 89.60% |
| contrast x0.5 | 75.74% | 81.8% | 83.86% |
| downsample to 16x16 | 41.15% | 64.6% | **50.65%** |

![Selective, CIFAR-10](assets/selective_cifar10.png)

### Selective prediction on GTSRB (threshold 0.9597)

| Condition | Overall acc | Coverage | Accuracy on answered |
| --- | --- | --- | --- |
| clean | 98.35% | 85.3% | 99.94% |
| gaussian noise, sd = 0.02 | 97.46% | 80.3% | 99.95% |
| gaussian noise, sd = 0.05 | 91.59% | 64.9% | 99.98% |
| gaussian noise, sd = 0.10 | 76.10% | **40.1%** | **100.00%** |
| gaussian blur | 96.30% | 77.2% | 99.96% |
| brightness x0.6 | 97.61% | 81.0% | 99.93% |
| contrast x0.5 | 95.72% | 73.5% | 99.97% |
| downsample to 16x16 | 93.33% | 65.7% | 99.96% |

![Selective, GTSRB](assets/selective_gtsrb.png)

On GTSRB, as input quality drops, coverage falls cleanly on its own — down to **40.1% coverage** under `sd = 0.10` Gaussian noise — while accuracy on answered signs stays above **99.9%** across every condition.

> **Correction:** Earlier versions of `analyze.py` and `selective.py` applied `CIFAR10_MEAN/STD` (`std ≈ 0.20`) when adding noise and scaling brightness on GTSRB (`mean = 0.5, std = 0.5`). That inflated effective Gaussian noise by ~2.5× and shifted brightness. After fixing `src/datasets.py` to normalize per dataset, the affected GTSRB rows changed as follows (overall acc / coverage / accepted acc):
> - `noise_0.02`: `91.58% / 64.9% / 99.94%` → `97.46% / 80.3% / 99.95%`
> - `noise_0.05`: `69.21% / 28.5% / 100.00%` → `91.59% / 64.9% / 99.98%`
> - `noise_0.10`: `41.37% / 3.7% / 100.00%` → `76.10% / 40.1% / 100.00%`
> - `dark`: `87.91% / 55.7% / 99.76%` → `97.61% / 81.0% / 99.93%`
>
> The qualitative behaviour (coverage drops with corruption while accepted accuracy stays ≥ 99.9%) remains intact.

### Try it on one image

```powershell
python predict.py D:/ai-data/gtsrb/gtsrb/GTSRB/Final_Test/Images/00000.ppm --dataset gtsrb --checkpoint outputs-gtsrb/best.pt
python predict.py my_photo.jpg --dataset cifar10
```

`predict.py` reads the temperature and threshold fitted by `selective.py` and exits with code `0` for `ACCEPT` and `2` for `DECLINE`.

## 3. Does calibration survive distribution shift?

Clean validation temperature scaling gives low in-distribution ECE, but real sensors experience domain shift. `reliability.py` evaluates **10 synthetic camera and driving corruptions × 5 severity levels** (`gaussian_noise`, `defocus_blur`, `motion_blur`, `low_light`, `contrast`, `fog`, `rain`, `glare`, `jpeg`, `low_res`), comparing 5 single calibrated/uncalibrated models (`seeds 1..5`) against their 5-member **Deep Ensemble**.

*(Scope note: corruptions are synthetic and applied at the 32×32 model input resolution after GTSRB resizing, rather than on raw full-resolution camera frames.)*

### CIFAR-10 across shift severities (mean over 10 corruptions)

| Severity | Acc (1x → Ens) | ECE (raw → TS → Ens) | AURC (1x → Ens) | Failure AUROC (1x → Ens) | Coverage (1x → Ens) | Acc on kept (1x → Ens) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (clean) | 86.0% → **88.3%** | 0.0241 → **0.0094** → 0.0396 | 0.0283 → **0.0212** | 0.8859 → **0.8928** | 89.9% → 90.4% | 90.8% → **92.6%** |
| 1 | 75.2% → **77.7%** | 0.0827 → 0.0595 → **0.0578** | 0.1026 → **0.0878** | 0.8412 → **0.8513** | 84.0% → 83.4% | 81.6% → **84.3%** |
| 2 | 64.8% → **67.2%** | 0.1444 → 0.1134 → **0.0796** | 0.1844 → **0.1650** | 0.8031 → **0.8158** | 78.7% → 76.7% | 72.5% → **75.6%** |
| 3 | 52.3% → **54.3%** | 0.2262 → 0.1887 → **0.1435** | 0.3180 → **0.2955** | 0.7554 → **0.7690** | 72.4% → 68.7% | 59.8% → **63.2%** |
| 4 | 43.6% → **45.4%** | 0.2812 → 0.2389 → **0.1818** | 0.4223 → **0.3984** | 0.7192 → **0.7351** | 67.8% → 62.7% | 51.0% → **54.4%** |
| 5 | 36.0% → **37.4%** | 0.3215 → 0.2758 → **0.2091** | 0.5175 → **0.4923** | 0.6858 → **0.7034** | 61.5% → 55.4% | 43.8% → **48.0%** |

![Reliability CIFAR-10](assets/reliability_cifar10.png)
![Corruption heatmap CIFAR-10](assets/corruption_heatmap_cifar10.png)

### GTSRB across shift severities (mean over 10 corruptions)

| Severity | Acc (1x → Ens) | ECE (raw → TS → Ens) | AURC (1x → Ens) | Failure AUROC (1x → Ens) | Coverage (1x → Ens) | Acc on kept (1x → Ens) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (clean) | 98.1% → **98.9%** | **0.0083** → 0.0164 → 0.0271 | 0.0008 → **0.0004** | 0.9699 → **0.9748** | 84.5% → 84.7% | 99.9% → **100.0%** |
| 1 | 95.5% → **97.0%** | **0.0194** → 0.0249 → 0.0455 | 0.0044 → **0.0022** | 0.9648 → **0.9715** | 75.5% → 75.2% | 99.9% → **100.0%** |
| 2 | 91.6% → **93.9%** | 0.0368 → **0.0320** → 0.0622 | 0.0137 → **0.0080** | 0.9581 → **0.9652** | 65.7% → 65.0% | 99.9% → 99.9% |
| 3 | 85.9% → **89.0%** | 0.0652 → **0.0398** → 0.0772 | 0.0313 → **0.0205** | 0.9433 → **0.9511** | 54.3% → 53.3% | 99.8% → **100.0%** |
| 4 | 78.5% → **82.7%** | 0.1038 → **0.0529** → 0.0953 | 0.0607 → **0.0428** | 0.9251 → **0.9337** | 42.5% → 40.9% | 99.2% → **99.6%** |
| 5 | 66.5% → **71.6%** | 0.1695 → **0.0713** → 0.0989 | 0.1281 → **0.0975** | 0.8986 → **0.9068** | 28.6% → 26.9% | 98.1% → **98.9%** |

![Reliability GTSRB](assets/reliability_gtsrb.png)
![Corruption heatmap GTSRB](assets/corruption_heatmap_gtsrb.png)

**What the shift curves show:**

1. **Clean calibration breaks under distribution shift.** On CIFAR-10, temperature scaling drops clean ECE from `0.0241` to `0.0094`, yet under severity 5 corruptions ECE climbs to `0.2758` (consistent with Ovadia et al., 2019). On GTSRB, raw ECE worsens from `0.0083` to `0.1695` at severity 5, while temperature scaling (`T ≈ 2.1`) keeps shifted ECE lower (`0.0713`).
2. **Single model vs. deep ensemble — clear ranking gains, honest noise ceiling:**
   - Across all severities `0..5` on both datasets, the 5-model ensemble consistently improves accuracy, AURC, failure-detection AUROC, and accuracy on accepted inputs.
   - On CIFAR-10, ensembling reduces shifted ECE at every severity `1..5` (`0.2758 → 0.2091` at severity 5). On GTSRB, averaging pre-calibrated (`T ≈ 2.1`) probabilities yields slightly underconfident predictions (`0.0989` vs `0.0713` ECE at severity 5, though still well below uncalibrated `0.1695`), while substantially improving selective risk (`AURC 0.1281 → 0.0975`).
   - **Does ensembling fix "confidently wrong" on CIFAR `gaussian_noise` severity 5?** Partially, not completely. A single calibrated model answers **71.7%** of noisy inputs at only **30.71%** accepted accuracy (ECE `0.4379`). The 5-model ensemble abstains slightly more (**65.4%** coverage) and lowers ECE (`0.3664`), but accepted accuracy remains **29.10%** (`AURC 0.5896`, `AUROC 0.6593`). Homogeneous CNN ensembles trained only on clean data still share high-frequency blind spots under strong additive noise; fixing that requires corruption-augmented training or an explicit OOD / input-quality detector.
   - On GTSRB `gaussian_noise` severity 5, where sign structure remains visible, ensembling boosts overall accuracy (`76.64% → 81.87%`), cuts AURC (`0.0416 → 0.0256`), raises AUROC (`0.9501 → 0.9559`), and keeps accepted accuracy at **100.00%** (coverage `39.2%`).

## Side experiment (negative result): Does active learning save labels?

`active_learning.py` compares random selection, predictive entropy, and k-means core-set on penultimate features under identical labelling budgets (start at 2,000 labels, +1,000/round for 5 rounds, 8 epochs/round, warm start).

| Labelled | random | entropy | core-set |
| --- | --- | --- | --- |
| 2,000 | 42.4 ± 1.6 | 43.3 ± 1.8 | 41.8 ± 2.8 |
| 3,000 | 54.5 ± 2.2 | 54.4 ± 0.8 | 52.7 ± 2.5 |
| 4,000 | 60.9 ± 1.6 | 55.7 ± 5.0 | 60.9 ± 2.6 |
| 5,000 | 64.6 ± 2.0 | 66.3 ± 0.5 | 64.8 ± 1.8 |
| 6,000 | 69.4 ± 1.2 | 67.4 ± 3.4 | 68.8 ± 0.8 |
| 7,000 | 70.2 ± 0.6 | 70.7 ± 3.1 | 71.7 ± 1.6 |

![Active learning](assets/active_learning_cifar10.png)

Mean ± std over three seeds on CIFAR-10. **In this setup** (a 0.55M-parameter CNN, 4%–14% labelling budget, large 1,000-image acquisition batches, warm-started rounds), no acquisition strategy consistently outperforms random sampling beyond seed variance (`±1` to `±5` points). A single-seed control run on imbalanced GTSRB also favored random (`71.4%` vs `50.3%` for entropy at 2,000 labels). For this regime, random labelling is the simpler, safer baseline.

## Project structure

```
cautious-vision/
├── main.py               # CLI entry point (train / evaluate, multi-seed)
├── analyze.py            # Robustness, efficiency, and error analysis (--dataset)
├── selective.py          # Temperature scaling and selective prediction
├── predict.py            # Single-image inference with ACCEPT/DECLINE exit code
├── train_ensemble.py     # Train multi-seed ensemble members sequentially
├── reliability.py        # Shift calibration & single-vs-ensemble benchmark
├── active_learning.py    # Side experiment: random vs entropy vs core-set
├── src/
│   ├── config.py         # Hyperparameters, init seed, split_seed, device
│   ├── data.py           # CIFAR-10 loaders + augmentation
│   ├── gtsrb.py          # GTSRB track-split loaders + augmentation
│   ├── datasets.py       # Dataset dispatch and pixel/normalized transforms
│   ├── model.py          # 0.55M-parameter VGG-style CNN
│   ├── engine.py         # Training/validation loops, checkpointing
│   ├── metrics.py        # ECE, temperature scaling, AURC, failure AUROC
│   ├── corruptions.py    # 10 synthetic corruptions x 5 severity levels
│   └── visualize.py      # Curves, confusion matrix, prediction grids
├── tests/                # Standard-library unittest suite (corruptions, metrics, datasets, model)
├── .github/workflows/    # GitHub Actions CI (runs unittest suite on CPU)
├── assets/               # Figures referenced in this README
├── run.cmd               # One-line entry points for Windows
├── requirements.txt      # Pinned dependencies
├── LICENSE
└── .gitignore
```

## Setup & Tests

Requires Python 3.10+.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Run the unit test suite (requires no dataset download and runs on CPU):

```powershell
python -m unittest discover -s tests -v
```

## Usage

Train or evaluate a single model:

```powershell
python main.py --mode train --dataset cifar10 --data-dir D:/ai-data/cifar10 --epochs 20 --seed 42
python main.py --mode evaluate --dataset cifar10 --data-dir D:/ai-data/cifar10
python main.py --mode train --dataset gtsrb --data-dir D:/ai-data/gtsrb --epochs 15 --output-dir outputs-gtsrb
```

Robustness, efficiency, and error analysis:

```powershell
python analyze.py --mode all --dataset cifar10 --data-dir D:/ai-data/cifar10
python analyze.py --mode robustness --dataset gtsrb --data-dir D:/ai-data/gtsrb --checkpoint outputs-gtsrb/best.pt --output-dir outputs-gtsrb
```

Selective prediction:

```powershell
python selective.py --dataset cifar10 --data-dir D:/ai-data/cifar10 --checkpoint outputs/best.pt
python selective.py --dataset gtsrb --data-dir D:/ai-data/gtsrb --checkpoint outputs-gtsrb/best.pt --output-dir outputs-gtsrb
```

Train 5-member ensembles and run the shift-reliability benchmark:

```powershell
python train_ensemble.py --dataset cifar10 --data-dir D:/ai-data/cifar10 --epochs 20 --out-root outputs-ens/cifar10
python reliability.py --dataset cifar10 --data-dir D:/ai-data/cifar10 --ens-dir outputs-ens/cifar10 --output-dir outputs-ens/cifar10

python train_ensemble.py --dataset gtsrb --data-dir D:/ai-data/gtsrb --epochs 15 --out-root outputs-ens/gtsrb
python reliability.py --dataset gtsrb --data-dir D:/ai-data/gtsrb --ens-dir outputs-ens/gtsrb --output-dir outputs-ens/gtsrb
```

Windows shortcuts are also available via `run.cmd` (`train`, `evaluate`, `analyze`, `selective`, `gtsrb`, `gtsrb-eval`, `gtsrb-robustness`, `ensemble`, `reliability`).

## License

MIT — see [LICENSE](LICENSE). Datasets keep their own terms.
