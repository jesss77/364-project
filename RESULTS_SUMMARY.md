# Real-Data Results Summary

**Status:** All KU Leuven (24/7/3 dev/test + rotation robustness + `int8`), Clemson All-day (Q3, Q7, Q9), and **corrected fold-normalized 7-fold Q5 personalization** (`fd1_personalization_cnn_7fold_foldnorm_v1`) results below are final and backed by saved run JSONs and 300-DPI charts in `results/figures/`.

Here is a summary of everything I completed on this branch: finishing the Clemson preprocessing pipeline on the real archive, running real-data training and hyperparameter tuning across **both datasets (18 total runs)** on Colab GPU, running `int8` quantization and Clemson meal failure analysis, and building a visualization notebook with poster-ready charts so everyone can inspect what happened.

---

## 1. What I Did

1. **Completed Phase 1 for Clemson All-day on real data:**
   - Ran `preprocess_clemson.py`, `validate_clemson_processed.py` (**0 errors**, `VALIDATION PASSED`), and `compute_clemson_normalization.py` on the full `SHMfiles.zip` (`354` recordings, `93,546` 6-minute windows).
   - Added `config/clemson_normalization.json` and the two processed audit files (`clemson_preprocessing_summary.json`, `clemson_processed_validation.json`).

2. **Trained, Tuned & Evaluated KU Leuven FD-I (`13` runs — Q1, Q2, Q4, Q6):**
   - Started with default baselines for all 4 architectures (`cnn`, `cnn_causal`, `cnn_gru`, `transformer`).
   - Diagnosed from validation precision/recall curves that default `--class-weight sqrt` (`[1.0, 10.6, 16.9]`) was causing excessive false-positive bites—especially on `cnn_causal` (`bite P = 0.318`, `bite MAE = 153.0`) and `transformer` (`bite P = 0.468`, `bite MAE = 89.1`).
   - Tuned learning rate, dropout, weight decay, channels, epochs, and class weighting (`--class-weight none`).
   - Evaluated the **4 winning validation configurations** once on the held-out **test split** (strictly keeping test untouched during tuning) and ran static/dynamic **`int8` quantization** (`quantize_fd1.py --eval-test`) on all 4 winners.

3. **Trained, Tuned & Analyzed Clemson All-day (`5` runs — Q3, Q7, Q9):**
   - Trained 5 configurations testing `pos_weight` (`sqrt`, `2.0`, `none`), learning rate, dropout, and weight decay.
   - Selected the best balanced model on validation (`clemson_cnn_pw_none`), scored it on the held-out **test split**, and ran `analyze_clemson_meals.py` on both validation and test for the **Q7** failure breakdown.

4. **Completed 7-Fold Q5 New-User Personalization (all 34 participants):**
   - Completed all 7 official folds (`fd1_personalization_cnn_fold0` through `fold6`) and merged them into `results/runs/fd1_personalization_cnn_7fold/personalization.json` (testing `0`, `1`, `2`, and `5` minutes of user calibration data with `head` vs. `all` layer fine-tuning).

5. **Created Visual Analysis & Poster Figures:**
   - Built and ran `results_analysis.ipynb` to visualize all 18 runs + Q5 7-fold personalization, export **7 high-resolution (300 DPI) figures** to `results/figures/`, and generate `results/clemson_model_comparison.csv`.

---

## 2. KU Leuven FD-I Results (Q1, Q2, Q4, Q6)

### Biggest Finding: Class Weighting Ablation (`sqrt` vs. `none`)
Switching from `--class-weight sqrt` to **`--class-weight none`** boosted **every single architecture** on validation because probabilities remained calibrated under `argmax`:

| Architecture | Baseline (`sqrt`) Val Bite F1 / MAE | Tuned (`none`) Val Bite F1 / MAE | Gain |
|---|---|---|---|
| **CNN-GRU** | `0.768` / `22.3` | **`0.822` / `21.3`** | `+0.054` F1 |
| **Dilated CNN** | `0.689` / `27.9` | **`0.820` / `27.4`** | `+0.131` F1 |
| **Causal CNN (0 s delay)** | `0.433` / `153.0` | **`0.734` / `38.7`** | **`+0.301` F1, 4× lower MAE** |
| **Transformer** | `0.549` / `89.1` | **`0.710` / `39.1`** | `+0.161` F1, 2.3× lower MAE |

### Final Unseen Test & `int8` Watch Results (4 Winning Runs)

| Model (`--class-weight none`) | Size (`f32 → int8`) | CPU Speed (`f32`) | Look-ahead | **Test Bite F1** (`f32` / `int8`) | **Test Drink F1** | **Test Bite MAE** (`f32` / `int8`) |
|---|---:|---:|---:|---:|---:|---:|
| **CNN-GRU** (`fd1_cnn_gru_cw_none`) | `0.56 → 0.31 MB` | `103 ms/min` | `15.0 s` | **`0.817`** / **`0.815`** | `0.834` | **`22.0`** / **`22.3`** |
| **Dilated CNN** (`fd1_cnn_cw_none`) | `0.87 → 0.27 MB` | **`5.7 ms/min`** | `7.9 s` | `0.776` / **`0.780`** | **`0.837`** | `24.7` / `23.7` |
| **Causal CNN** (`fd1_cnn_causal_cw_none`) | `0.87 → 0.27 MB` | **`5.7 ms/min`** | **`0.0 s`** | `0.751` / **`0.759`** | `0.787` | `28.7` / `26.7` |
| **Transformer** (`fd1_transformer_cw_none`) | `0.65 → 0.50 MB` | `9.0 ms/min` | `15.0 s` | `0.623` / `0.623` | `0.654` | `46.3` / `46.3` |

**Key Takeaways:**
- **Eating vs. Drinking (Q1):** On the unseen test set, `fd1_cnn_gru_cw_none` had **0 eating-predicted-as-drinking** and **0 drinking-predicted-as-eating**.
- **Eating Speed (Q2):** `fd1_cnn_gru_cw_none` reached **0.62 bites/min MAE** (`1.44 s` between-bite MAE) on validation and **0.86 bites/min MAE** (`1.80 s` between-bite MAE) on unseen test participants.
- **Accuracy vs. Efficiency (Q4 & Q6):** CNN-GRU wins accuracy (`0.817`), Dilated CNN is **18× faster on CPU** (`5.7 ms/min`), and Causal CNN hits `0.751` with **0.0 s delay** for the live demo. Static `int8` shrinks CNN & Causal CNN **3.2× down to 273 KB** with zero accuracy loss.

### Live Demo Look-Ahead, Rotation & Sensor-Noise Robustness (`0°–180°` Stress Tests)

To handle real smartwatch/phone orientation shifts and consumer IMU noise during live streaming (`results/rotation_stress_validation.json`, `results/noise_stress_validation.json`, and `results/figures/noise_stress_validation.png`), we trained causal CNNs (1 s and 4 s look-ahead) plus a 90°-augmented `CNN-GRU` with 3D rotation (`60°`, `90°`, `180°`) and combined sensor noise (`--noise-std 0.1 --bias-std 0.05 --scale-std 0.02`, plus a milder `0.05 / 0.02 / 0.05` variant).

#### Combined Exact-Angle + Sensor-Noise Stress Test (Validation Bite Event F1, `noise=0.1, bias=0.05, scale=0.02`)

| Run | Look-ahead | Clean Val Bite F1 / MAE | `0°` | `30°` | `45°` | `60°` | `90°` | `180°` | **Test Bite F1** (`f32` / `int8`) | **Test MAE** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fd1_cnn_causal_cw_none` (no aug) | `0 s` | `0.734` / `38.7` | `0.734` | `0.617` | `0.270` | `0.132` | `0.007` | `0.026` | `0.751` / `0.759` | `28.7` |
| `fd1_cnn_causal_la1_rot90` | `1 s` | `0.764` / `27.0` | `0.756` | `0.735` | `0.701` | `0.684` | `0.610` | `0.112` | `0.773` / `0.769` | `27.3` |
| **`fd1_cnn_causal_la1_rot90_noise` (Winner)** | **`1 s`** | **`0.780` / `28.4`** | **`0.782`** | `0.764` | **`0.738`** | **`0.716`** | `0.623` | `0.108` | **`0.790` / `0.788`** | **`20.7`** |
| `fd1_cnn_causal_la4_rot90_noise_mild` | `4 s` | **`0.794` / `25.3`** | `0.774` | **`0.772`** | `0.719` | `0.682` | `0.601` | `0.081` | — | — |
| `fd1_cnn_causal_la1_rot180` | `1 s` | `0.714` / `36.0` | `0.697` | `0.680` | `0.663` | `0.661` | `0.596` | `0.547` | `0.695` / `0.686` | `36.3` |
| **`fd1_cnn_causal_la1_rot180_noise_mild`** | **`1 s`** | **`0.739` / `33.7`** | `0.730` | `0.713` | `0.703` | `0.694` | `0.661` | **`0.617`** | `0.676` / `0.682` | `34.0` |
| `fd1_cnn_gru_rot90_noise` | `15 s` | `0.778` / `29.0` | `0.778` | **`0.772`** | `0.732` | `0.714` | **`0.683`** | `0.304` | — | — |

**Key Takeaways:**
- **Rotation + noise candidate (`fd1_cnn_causal_la1_rot90_noise`; dataset results):** Beats plain `la1_rot90` at **every angle `0°–90°`** under sensor noise (`0.782` at `0°`, `0.738` at `45°`, `0.716` at `60°`, `0.623` at `90°`), and on the **unseen test split** achieves **`0.790` Bite F1** (`0.788` at **`0.274 MB` `int8`**, `5.5 ms/min` CPU) and **`20.7` Bite MAE** — the **lowest test Bite MAE of any model in the project** (even lower than offline `CNN-GRU`'s `22.0`), at only **1 s** look-ahead.
- **Full `0°–180°` noise upgrade (`fd1_cnn_causal_la1_rot180_noise_mild`):** Beats old `la1_rot180` across every single angle `0°–180°` (+6.5 pts at `90°`: `0.596 → 0.661`, +7.0 pts at `180°`: `0.547 → 0.617`).
- **4 s look-ahead & GRU trade-offs:** `la4_rot90_noise_mild` reached the highest clean val Bite F1 (`0.794`), and `fd1_cnn_gru_rot90_noise` achieved the highest `90°` noisy F1 (`0.683`) and clean Drink F1 (`0.851`), but `la1_rot90_noise` stays stronger under `0°–60°` noise with `1 s` latency and `19×` faster CPU speed (`5.5` vs `109.1 ms/min`). Mild `2×` class weighting (`_w2`) underperformed unweighted `none` at every angle.

---

## 3. Clemson All-day Results (Q3, Q7, Q9)

### Validation Comparison (53 Full Days / 710 Hours)

| Run | Best Ep | Val Ep F1 | Meals Found (TPR) | False Alarms / Day | Time F1 | Start / End Err | Meals/Day MAE | Eating Min/Day MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `clemson_cnn_base` (`pw=sqrt`) | 6 | `0.748` | `77.6%` | `1.76` | `0.539` | `4.0 / 6.9 m` | `1.00` | `31.8 min` |
| `clemson_cnn_reg` (`pw=sqrt`, reg) | 5 | `0.780` | `77.6%` | `1.25` | `0.502` | `3.7 / 11.1 m` | `0.94` | `42.6 min` |
| `clemson_cnn_pw2_lr5e4` (`pw=2`) | 6 | `0.744` | `74.1%` | `1.49` | `0.575` | `3.3 / 5.4 m` | `1.08` | `25.1 min` |
| **`clemson_cnn_pw_none` (Selected)** | 10 | **`0.761`** | `74.1%` | **`1.22`** | **`0.586`** | **`3.1 / 5.6 m`** | **`0.92`** | **`22.2 min`** |
| `clemson_cnn_pw_none_reg` | 3 | `0.697` | `62.1%` | `0.95` | `0.591` | `2.4 / 4.3 m` | `1.28` | `19.5 min` |

*Why I chose `clemson_cnn_pw_none`:* Although `clemson_cnn_reg` had slightly higher val Episode F1 (`0.780`), it stretched meal end boundaries (`11.1 min` end error, Time F1 `0.502`, predicting `78.8` eating min/day vs. true `42.1`). `clemson_cnn_pw_none` gave the strongest overall balance across Episode F1, Time F1, false alarms/day, and daily totals.

### Unseen Test Results (`clemson_cnn_pw_none` — 53 Full Days / 706 Hours / 165 Meals)
- **Episode F1:** `0.694` (**`71.5%`** of meals detected: `118/165`; **`1.94` false alarms/day** = `0.08/hr`)
- **Time F1:** `0.551` | **Boundary Errors:** Start `4.1 min`, End `6.5 min`
- **Daily Totals (Q9):** True `3.11` vs. Predicted `3.30` meals/day (**MAE `1.02`**); True `47.9` vs. Predicted `57.6` eating min/day (**MAE `25.9 min`**)

### Failure Analysis Highlights (Q7 — `meal_breakdown_test.json`)
- **Short meals / snacks are missed most:** Detection drops smoothly with duration — `30+ min` (**`85.7%`**), `15–30 min` (**`79.2%`**), `5–15 min` (**`71.1%`**), **`< 5 min` (`45.5%`)**. Similarly, Lunch (`79.2%`) and Dinner (`75.0%`) outperform Snacks (`63.0%`), since 6-minute windows dilute brief eating episodes.
- **Left-handed drop:** Right-handed recordings (`Right`/`R`) achieved **`74.3%`** detection (`110/148`), whereas Left-handed (`Left`) dropped to **`33.3%`** (`4/12`) — likely due to right-hand dominance in training and mirrored left-wrist IMU axes.
- **Age & Context:** Ages `25–40` hit **`87.8%`** (`1.35` FP/day) vs. `under 25` at **`62.2%`** (`2.37` FP/day); `Restaurant` & `Office` both reached **`80.0%`**.

---

## 4. KU Leuven 7-Fold New-User Personalization (Q5 — All 34 Participants)

Final leakage-free results from `results/runs/fd1_personalization_cnn_7fold_foldnorm_v1/` using the official 7 participant-independent folds (`config/fd1_folds.json`, CNN with `--class-weight none`, 30 adaptation epochs, BatchNorm frozen, and **per-fold training-only normalization** audited in `fold_0/normalization.json` through `fold_6/normalization.json`):

| Variant | Eat F1 (mean ± SD) | Drink F1 | Bite F1 (mean ± SD) | Median Bite F1 | Bite F1 Wins | Bite MAE (mean / med) |
|---|---:|---:|---:|---:|---:|---:|
| **`base` (0 min, zero-shot)** | `0.631 ± 0.147` | **`0.809`** | `0.756 ± 0.130` | `0.808` | — | **`22.6`** / `16.0` |
| **`head_1min`** | `0.657 ± 0.125` | `0.754` | `0.758 ± 0.159` | `0.781` | **`23/34`** | `29.6` / `12.5` |
| **`all_1min`** | `0.658 ± 0.132` | `0.789` | **`0.771 ± 0.161`** | **`0.834`** | **`23/34`** | `32.8` / `15.0` |
| `head_2min` | `0.666 ± 0.125` | `0.761` | `0.752 ± 0.155` | `0.779` | `21/34` | `27.6` / `18.0` |
| `all_2min` | `0.666 ± 0.149` | `0.783` | `0.764 ± 0.181` | `0.820` | `22/34` | `49.1` / **`11.0`** |
| `head_5min` | `0.652 ± 0.139` | `0.657` | `0.705 ± 0.172` | `0.753` | `12/34` | `55.9` / `30.5` |
| `all_5min` | **`0.670 ± 0.134`** | `0.743` | `0.756 ± 0.147` | `0.779` | `17/34` | `24.0` / `13.0` |

**Key Takeaways:**
- **Zero-shot generalization (leakage-free):** Across all 34 held-out users, the unadapted CNN achieves **`0.756` Bite F1** (median `0.808`), **`0.809` Drink F1**, and **`22.6` Bite MAE** (median `16.0`).
- **1-minute adaptation improves both average Bite F1 and struggling users:** `all_1min` lifts mean Bite F1 from **`0.756 → 0.771`** (median **`0.808 → 0.834`**, improving **23/34** users) and drops median MAE (`16.0 → 15.0`) while keeping Drink F1 high (`0.789`). On the **9 hardest unseen users** (`base eat F1 < 0.55`), **1 min** raises Eat F1 from **`0.445 → 0.559` (+0.114)**, with top Bite F1 gains on **P7 (`0.531 → 0.871`, +0.340)**, **P4 (`0.406 → 0.616`, +0.210)**, and **P33 (`0.613 → 0.768`, +0.155)**.
- **High variance & 5-min head overfitting:** A few users with unrepresentative initial bouts degrade sharply under adaptation (**P3:** `0.624 → 0.282`, **P12:** `0.659 → 0.421`), which inflates mean MAE (`22.6 → 32.8` for `all_1min`), and `head_5min` overfits heavily (`Bite F1 0.705`, `Drink F1 0.809 → 0.657`, `MAE 55.9`).
- **Comparison with original provisional run:** The earlier run (`fd1_personalization_cnn_7fold`, preserved for reference) reused dev-split normalization (`base` Bite F1 `0.791`, `all_1min 0.776`, `head_5min 0.708`). Fixing per-fold normalization lowered the zero-shot baseline (`0.791 → 0.756`) and confirmed the same core pattern: short 1-min adaptation helps hardest users most while 5-min `head` tuning overfits and forgets drinking.

---

## 5. Files Added

- `config/clemson_normalization.json` & `config/fd1_folds.json` — Clemson normalization stats and official KU Leuven 7-fold split
- `results/data_audit/clemson_preprocessing_summary.json` & `clemson_processed_validation.json` — Clemson processed data audit (0 errors)
- `results/fd1_model_comparison.csv` & `results/clemson_model_comparison.csv` — Master comparison tables for all 18 runs
- `results/runs/` — All KU Leuven & Clemson training runs + Q5 7-fold personalization runs (final fold-normalized `fd1_personalization_cnn_7fold_foldnorm_v1` with `fold_0..6/normalization.json`, plus preserved original `fd1_personalization_cnn_7fold`), with verified final `best.pt` checkpoints tracked in `results/final_model_checkpoints.json`
- `results_analysis.ipynb` — Rendered Matplotlib analysis notebook viewable directly on GitHub
- `results/figures/01_...png` through `07_fd1_q5_personalization.png` — 7 high-resolution (300 DPI) poster-ready charts

---

## 6. Apple Watch findings (11 December 2026)

Four selected models were compared on the same saved watch recordings. In two
counted trials, the wearer reported three bites and six sips per hand. With the
original axes, `rot90_noise` emitted 2 bite / 1 sip events on the left and
3 bite / 3 sip events on the right. The other model counts, orientation
trade-offs, missing-data intervals and positive controls are documented in
[WATCH_VALIDATION.md](WATCH_VALIDATION.md) and
[the aggregate results JSON](results/watch_validation_2026-12-11.json).
These are predicted counts, not matched-event precision, recall or F1.
The provisional demo configuration is `rot90_noise`, `sensor_logger`, `watch`,
axes `x,y,z`, on the right eating hand; no model or axis defaults were changed.
Real-watch Clemson meal accuracy remains unverified.

## 7. What's Next

1. **Live Validation & Demo:** Retain the provisional watch configuration above, annotate actual events/negative periods, and verify the hosted deployment. Test the Clemson watch meal path separately if claiming live meal accuracy, and record a backup demonstration.
2. **A1 Poster & Pitch Prep:** Update the A1 portrait poster/report with corrected Q5, augmentation results and watch limitations; rehearse the pitch and individual Q&A.
