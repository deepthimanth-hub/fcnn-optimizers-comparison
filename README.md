# Comparing Optimizers for Backpropagation in a Fully Connected Neural Network

**CS601T: Deep Learning | Programming Assignment III | Group 29 | Autumn 2026**

A fully connected neural network (FCNN) trained on a five-class subset of MNIST (digits 1, 3, 6, 7, 9) with seven optimization algorithms, to compare how many epochs each needs to converge and how well each classifies. The network, backpropagation, and every optimizer update rule are implemented from scratch in NumPy (no deep learning framework). Three architectures (3, 4 and 5 hidden layers) are each trained with all seven optimizers from identical initial weights, giving 21 training runs.

| Optimizer | Batch size |
|-----------|-----------|
| SGD | 1 |
| Batch (vanilla) gradient descent | Full training set |
| SGD + Momentum (generalized delta rule) | 1 |
| SGD + Nesterov accelerated gradient (NAG) | 1 |
| AdaGrad | Full training set |
| RMSProp | Full training set |
| Adam | 1 |

## Team

| Name | Roll Number |
|------|-------------|
| Deepthimanth | MC23BT008 |
| Sujith | CS23BT023 |
| Dayakar | CS23BT047 |

## Repository Structure

```
.
├── Group29_Assignment3_code/
│   ├── data_utils.py              # Loads Group_29 JPEGs, flattens to 784-d, scales to [0,1], one-hot labels
│   ├── network.py                 # From-scratch FCNN: ReLU hidden layers, softmax output, cross-entropy, backprop
│   ├── optimizers.py              # SGD, Batch GD, Momentum, NAG, AdaGrad, RMSProp, Adam (explicit update rules)
│   ├── run_experiments.py         # Trains all 3 architectures x 7 optimizers (21 runs), resumable
│   ├── compute_best_cm.py         # Reproduces the best run and computes train/test confusion matrices
│   ├── make_report_assets.py      # Builds CSV tables and all figures from results/
│   ├── build_report.py            # Assembles the PDF report
│   ├── results/                   # Per-run JSON results, summary CSV tables, confusion-matrix arrays
│   └── figs/                      # Loss-curve and confusion-matrix plots
├── Group_29/
│   ├── train/{1,3,6,7,9}/         # 2,277 images per class
│   ├── val/{1,3,6,7,9}/           # 759 images per class
│   └── test/{1,3,6,7,9}/          # 759 images per class
├── Group29_Assignment3_report.pdf
└── README.md
```

## Requirements

- Python 3.8+
- NumPy
- Pillow
- Matplotlib
- ReportLab (only needed to rebuild the PDF report)

```bash
pip install numpy pillow matplotlib reportlab
```

## How to Run

Place the `Group_29/` dataset folder next to the scripts (or set the `GROUP29_DATA_ROOT` environment variable to its path), then run in order:

```bash
python data_utils.py          # builds and caches the numpy dataset
python run_experiments.py     # trains all 21 (architecture, optimizer) combinations
python compute_best_cm.py     # reproduces the best combo and saves its confusion matrices
python make_report_assets.py  # builds the CSV tables and figures
python build_report.py        # produces the PDF report
```

`run_experiments.py` and `compute_best_cm.py` checkpoint their progress and resume if interrupted. Pre-computed results are already included in `results/` and `figs/`.

## Experimental Setup

| Setting | Value |
|---------|-------|
| Dataset | 5-class MNIST subset (digits 1, 3, 6, 7, 9), 28x28 flattened to 784-d, scaled to [0, 1] |
| Split (provided) | 11,385 train / 3,795 val / 3,795 test (60/20/20, balanced per class) |
| Hidden activation | ReLU |
| Output activation | Softmax (5 classes) |
| Loss | Categorical cross-entropy |
| Weight initialisation | He (Kaiming) normal, biases zero; same seed per architecture so all 7 optimizers start from identical weights |
| Learning rate (η) | 0.001 for all optimizers |
| Momentum (μ) | 0.9 (generalized delta and NAG) |
| RMSProp | β = 0.99, ε = 1e-8 |
| Adam | β1 = 0.9, β2 = 0.999, ε = 1e-8 |
| Stopping criterion | \|E(e) − E(e−1)\| < 1e-4 on average training loss |
| Epoch safety cap | 15 epochs (batch size 1), 1,500 epochs (full batch) |

Architectures:

| Name | Layer sizes | Hidden layers | Parameters |
|------|-------------|---------------|------------|
| ArchA | 784 → 32 → 16 → 8 → 5 | 3 | 25,829 |
| ArchB | 784 → 48 → 32 → 16 → 8 → 5 | 4 | 39,957 |
| ArchC | 784 → 64 → 32 → 16 → 8 → 8 → 5 | 5 | 53,101 |

> **Note on the epoch cap:** experiments ran on a single CPU with a time limit, so a safety cap was enforced alongside the true stopping rule. Runs that hit the cap without meeting the 1e-4 criterion are marked with `*` below and reported as not converged. Raise `MAX_EPOCHS_SGD_LIKE` / `MAX_EPOCHS_FULLBATCH` in `run_experiments.py` for a stricter pass.

## Results

### Epochs run (`*` = criterion not met)

| Optimizer | ArchA (3 hidden) | ArchB (4 hidden) | ArchC (5 hidden) |
|-----------|-----------------|------------------|------------------|
| SGD | 15* | 15* | 15* |
| Batch GD | 1500* | 1500* | 1500* |
| Momentum | 15* | 15* | 15* |
| NAG | 15* | 15* | 15* |
| AdaGrad | 1500* | 1034 | 1355 |
| RMSProp | 76 | 114 | 129 |
| Adam | 13 | 15* | 10* |

### Validation accuracy

| Optimizer | ArchA | ArchB | ArchC |
|-----------|-------|-------|-------|
| SGD | 98.18% | 98.39% | 98.18% |
| Batch GD | 71.15% | 47.54% | 56.52% |
| Momentum | 98.16% | 98.16% | 98.50% |
| NAG | 98.37% | 98.58% | 98.37% |
| AdaGrad | 77.81% | 97.02% | 95.94% |
| RMSProp | 94.15% | 97.58% | 96.68% |
| Adam | 98.47% | **98.68%** | 98.52% |

Training and test accuracy for all 21 runs are in the [report](Group29_Assignment3_report.pdf) (Table 6).

### Best configuration (selected on validation accuracy): ArchB + Adam

| Metric | Value |
|--------|-------|
| Architecture | 784-48-32-16-8-5 (4 hidden layers) |
| Optimizer | Adam (η = 0.001, β1 = 0.9, β2 = 0.999) |
| Epochs executed | 15 |
| Training accuracy | 99.82% |
| Validation accuracy | 98.68% |
| Test accuracy | 98.23% |

Test confusion matrix (rows = true, columns = predicted):

| True \ Pred | 1 | 3 | 6 | 7 | 9 |
|-------------|-----|-----|-----|-----|-----|
| 1 | 752 | 2 | 2 | 3 | 0 |
| 3 | 3 | 744 | 1 | 6 | 5 |
| 6 | 1 | 0 | 755 | 0 | 3 |
| 7 | 4 | 4 | 1 | 743 | 7 |
| 9 | 5 | 5 | 2 | 13 | 734 |

Per-class precision, recall and F1, the training confusion matrix, and all loss-curve plots are in the report.

## Key Observations

- **Epochs are not a neutral unit:** one epoch of batch-size-1 SGD performs 11,385 updates, while one epoch of batch GD performs exactly one. Convergence in "15 epochs" vs. "1,500 epochs" is therefore not a measure of intrinsic efficiency.
- **Batch GD performs worst:** its gradient is exact, but 1,500 updates at η = 0.001 is far too little movement. Final losses (0.93–1.19) are close to an uninformative classifier (log 5 ≈ 1.61), and accuracy is only 47–71%.
- **AdaGrad vs. RMSProp:** AdaGrad's accumulated squared gradients only grow, so its effective step size decays toward zero. It can satisfy the loss-change test while still at high loss. RMSProp's moving average avoids this and converges in 76–129 epochs to a much lower loss.
- **Plain SGD is competitive:** at batch size 1, SGD matches momentum and NAG (about 98.1–98.4% test accuracy), as single-example gradient noise already provides much of momentum's benefit on this near-separable task.
- **Adaptive methods lead on validation accuracy:** Adam is best or near-best on every architecture, with NAG close behind.
- **Depth does not help here:** best validation accuracy differs by only about 0.2 percentage points across 3, 4 and 5 hidden layers (98.47%, 98.68%, 98.52%).
- **Error structure:** the largest confusion in the best model is 9 → 7 (13 images), reflecting visual similarity between the digits in a flattened-pixel model.

## Acknowledgements

Course: CS601T Deep Learning, Autumn 2026 (Programming Assignment III).
