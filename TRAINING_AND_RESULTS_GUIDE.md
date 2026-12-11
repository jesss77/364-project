# Training, Results & Analysis Guide

This guide explains how to reproduce all datasets, model training runs, evaluations, quantization benchmarks, 7-fold personalization (Q5), rotation robustness stress tests, and all 8 publication figures from scratch.

> **Fastest option (recommended for TAs / reviewers):** All training experiments can be reproduced directly on a free Google Colab T4 GPU using the three notebooks in `scripts/`, or locally via the CLI commands below.

---

## 1. Environment Setup (Local CLI)

From the repository root (`364-project/`):

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

> Install the CUDA-enabled PyTorch wheel if training locally on an NVIDIA GPU, or run the Colab notebooks below with **Runtime → Change runtime type → T4 GPU**.

---

## 2. Quickest Way: Reproduce via Google Colab Notebooks

| Experiment | Notebook | What It Reproduces |
|---|---|---|
| **Main KU Leuven & Clemson Training (Q1–Q4, Q6, Q7, Q9)** | [`scripts/colab_train.ipynb`](scripts/colab_train.ipynb) | Downloads & validates both datasets, runs `sqrt` vs. `none` ablations across all 4 KU Leuven architectures + 5 Clemson runs, scores the unseen test splits, runs `int8` quantization, and runs Clemson Q7 failure breakdowns. |
| **Live Demo Rotation Robustness (`rot60`, `rot90`, `rot180`)** | [`scripts/colab_demo_robustness.ipynb`](scripts/colab_demo_robustness.ipynb) | Trains causal + 1 s look-ahead rotation-augmented models, runs the `0°–180°` orientation stress test (`rotation_stress_validation.png`), and evaluates the winning `rot90` checkpoint on test + `int8`. |
| **Q5 7-Fold New-User Personalization (All 34 Users)** | [`scripts/colab_q5_personalization.ipynb`](scripts/colab_q5_personalization.ipynb) | Runs all 7 official folds with strict per-fold training-only normalization (`fold_0..6/normalization.json`) for `0, 1, 2, 5 min` (`head` vs. `all`). |

---

## 3. Step-by-Step CLI Reproduction

### Step 3A — Download, Preprocess & Validate Data

#### KU Leuven FD-I (64 Hz → 16 Hz, 34 participants, 60,310 windows)
```bash
python scripts/data/download_data.py --dataset kuleuven --file FD-I.zip
python scripts/data/download_data.py --dataset kuleuven --file FD1_7_fold_id_list.zip
python scripts/data/create_fd1_dev_split.py
python scripts/data/preprocess_fd1.py
python scripts/data/validate_fd1_processed.py
python scripts/data/compute_fd1_normalization.py
```

#### Clemson All-day (15 Hz, 354 recordings, 93,546 windows)
Download `EVENTfiles.zip`, `ShimmerDemographics.xlsx`, and `SHMfiles.zip` into `data/raw/clemson_allday/` (exact URLs and SHA-256 checksums are in `data/metadata/clemson_allday_downloads.json` and Cell 10 of `scripts/colab_train.ipynb`), then run:
```bash
python scripts/data/preprocess_clemson_events.py
python scripts/data/validate_clemson_alignment.py
python scripts/data/create_clemson_dev_split.py
python scripts/data/preprocess_clemson.py
python scripts/data/validate_clemson_processed.py
python scripts/data/compute_clemson_normalization.py
```

---

### Step 3B — Train KU Leuven Gesture Models (Q1, Q2, Q4)

> **Quick 2-minute CPU/GPU smoke test:** add `--epochs 2 --max-train-windows 2000`.

#### 1. Original `--class-weight sqrt` Baselines (Ablation)
```bash
python scripts/train/train_fd1.py --model cnn --class-weight sqrt --run-name fd1_cnn
python scripts/train/train_fd1.py --model cnn --causal --class-weight sqrt --run-name fd1_cnn_causal
python scripts/train/train_fd1.py --model cnn_gru --class-weight sqrt --run-name fd1_cnn_gru
python scripts/train/train_fd1.py --model transformer --class-weight sqrt --run-name fd1_transformer
```

#### 2. Final Unweighted (`--class-weight none`) Models
*(Add `--eval-test` only for the final selected runs.)*
```bash
python scripts/train/train_fd1.py --model cnn_gru --class-weight none --lr 5e-4 --dropout 0.2 --weight-decay 1e-3 --epochs 35 --patience 8 --eval-test --run-name fd1_cnn_gru_cw_none
python scripts/train/train_fd1.py --model cnn --class-weight none --lr 3e-4 --dropout 0.2 --weight-decay 1e-3 --epochs 35 --patience 8 --eval-test --run-name fd1_cnn_cw_none
python scripts/train/train_fd1.py --model cnn --causal --class-weight none --lr 5e-4 --dropout 0.2 --epochs 30 --patience 7 --eval-test --run-name fd1_cnn_causal_cw_none
python scripts/train/train_fd1.py --model transformer --class-weight none --lr 3e-4 --dropout 0.2 --weight-decay 1e-3 --epochs 35 --patience 8 --eval-test --run-name fd1_transformer_cw_none
```

#### 3. Rotation + Sensor-Noise Robust Live Demo Models & Stress Tests
```bash
# Selected live-demo candidate: 1 s look-ahead + 90° rotation + Gaussian sensor noise/bias/scale
python scripts/train/train_fd1.py --model cnn --causal --class-weight none --lookahead-seconds 1 --rotate-degrees 90 --noise-std 0.1 --bias-std 0.05 --scale-std 0.02 --lr 5e-4 --dropout 0.2 --epochs 30 --patience 7 --eval-test --run-name fd1_cnn_causal_la1_rot90_noise

# Rotation-only baselines (90° and 180°)
python scripts/train/train_fd1.py --model cnn --causal --class-weight none --lookahead-seconds 1 --rotate-degrees 90 --lr 5e-4 --dropout 0.2 --epochs 30 --patience 7 --eval-test --run-name fd1_cnn_causal_la1_rot90
python scripts/train/train_fd1.py --model cnn --causal --class-weight none --lookahead-seconds 1 --rotate-degrees 180 --lr 5e-4 --dropout 0.2 --epochs 30 --patience 7 --eval-test --run-name fd1_cnn_causal_la1_rot180

# Exact-angle + sensor-noise stress test across 0°–180° (saves CSV, JSON & PNG)
python scripts/train/rotation_stress_fd1.py fd1_cnn_causal_cw_none fd1_cnn_causal_la1_rot90 fd1_cnn_causal_la1_rot90_noise fd1_cnn_causal_la1_rot180 --split validation --angles 0 15 30 45 60 90 180 --repeats 2 --noise-std 0.1 --bias-std 0.05 --scale-std 0.02 --output-name noise_stress_validation
```

#### 4. Compare All KU Leuven Runs & Run `int8` Quantization (Q6)
```bash
python scripts/train/compare_fd1_runs.py
python scripts/train/quantize_fd1.py fd1_cnn_cw_none --eval-test
python scripts/train/quantize_fd1.py fd1_cnn_causal_cw_none --eval-test
python scripts/train/quantize_fd1.py fd1_cnn_causal_la1_rot90 --eval-test
python scripts/train/quantize_fd1.py fd1_cnn_causal_la1_rot180 --eval-test
```

---

### Step 3C — Train & Analyze Clemson All-Day Meal Detector (Q3, Q7, Q9)

```bash
# Baseline (pos_weight=sqrt) vs. selected model (pos_weight=none)
python scripts/train/train_clemson.py --pos-weight sqrt --epochs 20 --patience 5 --run-name clemson_cnn_base
python scripts/train/train_clemson.py --pos-weight none --epochs 25 --patience 6 --eval-test --run-name clemson_cnn_pw_none

# Q7 failure breakdown by duration, meal type, context, BMI, age, handedness
python scripts/train/analyze_clemson_meals.py clemson_cnn_pw_none --split validation
python scripts/train/analyze_clemson_meals.py clemson_cnn_pw_none --split test
```

---

### Step 3D — Run Q5 7-Fold Personalization (Strict Per-Fold Normalization)

> Choose a fresh `--run-name` (e.g., `_repro`), because `personalize_fd1.py` refuses to overwrite an existing non-empty run folder. Pass `--folds 0` for a ~7-minute single-fold check, or omit `--folds` for all 7 folds (34 participants).

```bash
python scripts/train/personalize_fd1.py \
  --model cnn --class-weight none \
  --epochs 10 --batch-size 64 --lr 0.001 \
  --adapt-epochs 30 --adapt-lr-head 0.001 --adapt-lr-all 0.0001 \
  --budgets 1 2 5 --modes head all --seed 42 --device cuda \
  --run-name fd1_personalization_cnn_7fold_foldnorm_repro
```

Each fold writes its own training-only normalization audit to `fold_0/normalization.json` … `fold_6/normalization.json`.

---

## 4. Generating All Analysis Tables & Figures

All summary numbers and 300-DPI charts are already committed under `results/`, and can be regenerated at any time by running:

1. **Main Analysis Notebook:** Open and run all cells in [`results_analysis.ipynb`](results_analysis.ipynb) (works locally on CPU without raw datasets — reads directly from `results/runs/` and `results/*.csv`).
   - Generates `results/figures/01_fd1_class_weight_ablation.png` through `07_fd1_q5_personalization.png`.
2. **Rotation Stress Chart:** Generated by `scripts/train/rotation_stress_fd1.py` → `results/figures/rotation_stress_validation.png`.
3. **Summary Tables:**
   - [`RESULTS_SUMMARY.md`](RESULTS_SUMMARY.md) — Narrative summary of all tasks (Q1–Q9).
   - [`results/fd1_model_comparison.csv`](results/fd1_model_comparison.csv) & [`results/clemson_model_comparison.csv`](results/clemson_model_comparison.csv) — Full run metrics.
   - [`results/final_model_checkpoints.json`](results/final_model_checkpoints.json) — SHA-256 verified list of the tracked `best.pt` checkpoints.

---

## 5. Software & Regression Checks (No Raw Datasets Required)

Verify the live pipeline, Apple Watch parser, local dashboard setup, and per-fold Q5 normalization logic in seconds:

```bash
python -m unittest discover -s tests -v
```
