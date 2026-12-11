# CMPS 364 - Eating Behavior Detection

Course project for Advanced Machine Learning at the American University of Beirut (AUB).

This project uses wrist accelerometer and gyroscope data to address two complementary tasks:

- **Gesture detection:** detecting individual eating and drinking gestures using the KU Leuven FD-I dataset.
- **Eating episode detection:** detecting complete eating episodes using the Clemson All-day dataset.

The models are trained and evaluated separately. Integration with Sensor Logger enables inference on previously recorded sensor data and live wrist movements using a smartphone or Apple Watch.

**Team:** Jessy Karamaoun, Hikmat Audi, Youssef Shawwa, and Ali Deeb.

## Quick-Start Guides (Start Here)

- **[Complete Results Summary (`RESULTS_SUMMARY.md`)](RESULTS_SUMMARY.md)** — All final metrics, comparison tables, ablations (`sqrt` vs. `none`, rotation stress tests, `int8`), Clemson failure breakdowns, and leak-free 7-fold Q5 personalization results.
- **[Training, Results & Analysis Guide (`TRAINING_AND_RESULTS_GUIDE.md`)](TRAINING_AND_RESULTS_GUIDE.md)** — How to download/preprocess both datasets, reproduce all training runs (Colab or CLI), run leak-free 7-fold Q5 personalization, and regenerate all analysis tables and figures.
- **[Live Demo, Web Server & Sensor Logger Guide (`DEMO_AND_DEPLOYMENT_GUIDE.md`)](DEMO_AND_DEPLOYMENT_GUIDE.md)** — How to launch the local dashboard, start the FastAPI server + Firebase web interface (including `.env.example` / `FIREBASE_API_KEY` setup), and connect Sensor Logger on a phone or Apple Watch.
- **[Environment Variables Template (`.env.example`)](.env.example)** — Sample `.env` showing the required `FIREBASE_API_KEY` and optional FastAPI server variables.

## Table of Contents

- [Data](#data)
- [Local Demo](#local-demo)
- [Hosted Dashboard](#hosted-dashboard)
- [Models and Saved Results](#models-and-saved-results)
- [Current Status and Remaining Work](#current-status-and-remaining-work)
- [Research Code and Evaluation](#research-code-and-evaluation)
- [Limitations and Data Handling](#limitations-and-data-handling)
- [Data Preparation Reference](#data-preparation-reference)
- [Course Deliverables](#course-deliverables)

## Data

| Dataset | Labels and Purpose | Preparation |
|---|---|---|
| KU Leuven FD-I | Video-labelled eating, drinking and other movements from 34 participants wearing sensors on both wrists. Used for gesture detection, bite counting and eating speed estimation. | 64 Hz downsampled to 16 Hz; wrists processed separately; 60-second windows with a 30-second stride. |
| Clemson All-day | Logged eating periods across 354 recordings from 351 participants. Used for episode detection and daily eating statistics. | 15 Hz; six-minute windows with a three-minute stride. |

KU Leuven's development split contains 24 training, 7 validation and 3 test participants. Both wrists of each participant remain in the same split.

Clemson uses 248 training, 53 validation and 53 test recording IDs. Its metadata does not provide a separate participant identity key to establish whether an individual appears under multiple recording IDs.

Development-split normalization is computed exclusively from training data. Q5 calculates normalization independently from each fold's training recordings, and the corrected seven-fold run (`fd1_personalization_cnn_7fold_foldnorm_v1`) is complete with per-fold normalization audit files.

## Local Demo

Run the live eating-behavior dashboard locally (no Firebase or API key required) using Python and Sensor Logger on a smartphone or Apple Watch, or replay saved `.zip` / `.jsonl` / CSV recordings.

For full installation, interactive browser setup (`run_live.py --setup`), Apple Watch / Phone Sensor Logger settings, replay commands, and troubleshooting, see:

- **[Live Demo, Web Server & Sensor Logger Guide (`DEMO_AND_DEPLOYMENT_GUIDE.md`)](DEMO_AND_DEPLOYMENT_GUIDE.md)**

## Hosted Dashboard

The hosted web application runs on Vercel + Render with Firebase Google Sign-In and Firestore session history:

| Component | URL |
|---|---|
| Hosted Dashboard | [bite-monitor.vercel.app](https://bite-monitor.vercel.app/) |
| Backend API | [bite-monitor-api.onrender.com](https://bite-monitor-api.onrender.com/) |

For hosted session steps, local FastAPI + `web/` startup, Docker instructions, and `FIREBASE_API_KEY` / `web/build-config.cjs` configuration, see:

- **[Live Demo, Web Server & Sensor Logger Guide (`DEMO_AND_DEPLOYMENT_GUIDE.md`)](DEMO_AND_DEPLOYMENT_GUIDE.md#3-option-b--full-web-app-fastapi-backend--firebase-frontend)**
- **[Environment Variables Template (`.env.example`)](.env.example)**

## Models and Saved Results

Nine verified `best.pt` checkpoints (eight KU Leuven gesture models and one Clemson meal model) are tracked under `results/runs/` and indexed with SHA-256 checksums in [`results/final_model_checkpoints.json`](results/final_model_checkpoints.json).

### Headline Unseen-Test & Cross-User Results

| Task / Model | Run | Headline Result |
|---|---|---|
| Best offline gesture model (KU Leuven, 15 s look-ahead) | `fd1_cnn_gru_cw_none` | **0.817** Bite F1, **0.834** Sip F1, `0/0` mix-ups, `22.0` MAE, `0.86` bites/min MAE |
| Rotation + noise candidate (dataset test; 1 s look-ahead; `0.27 MB` int8) | `fd1_cnn_causal_la1_rot90_noise` | **0.790** Bite F1 (**0.788** int8), **`20.7` MAE** (lowest test MAE overall), `5.5 ms/min` |
| Best efficiency/accuracy non-causal CNN (`0.27 MB` int8, `5.7 ms/min`) | `fd1_cnn_cw_none` | **0.776** Bite F1 (**0.780** int8), **0.837** Sip F1 |
| Live rotation-only gesture model (1 s look-ahead, `0°–90°`) | `fd1_cnn_causal_la1_rot90` | **0.773** Bite F1 (**0.769** int8), **0.772** Sip F1 |
| Full `0°–180°` rotation-robust gesture model (1 s look-ahead) | `fd1_cnn_causal_la1_rot180` | **0.695** Bite F1 (`rot180_noise_mild` boosts noisy `90°/180°` val F1 to `0.661/0.617`) |
| Full-day meal detection (Clemson, 53 test days / 165 meals) | `clemson_cnn_pw_none` | **0.694** Episode F1, `71.5%` meals found (`118/165`), `1.94` FP/day, `1.02` meals/day MAE |
| 7-fold cross-user personalization (Q5, 34 users, fold-only norm) | `fd1_personalization_cnn_7fold_foldnorm_v1` | Zero-shot **0.756** Bite F1 → `all_1min` **0.771** (23/34 improved; hardest 9 users `+0.114` Eat F1) |

For all detailed tables, ablations (`sqrt` vs. `none`, rotation stress tests, `int8`, Q7 failure breakdowns, Q5 per-fold audits), 300-DPI figures, and step-by-step reproduction instructions, see:

- **[Complete Results Summary (`RESULTS_SUMMARY.md`)](RESULTS_SUMMARY.md)**
- **[Rendered Analysis Notebook (`results_analysis.ipynb`)](results_analysis.ipynb)** and **[Figures (`results/figures/`)](results/figures/)**
- **[Training, Results & Analysis Guide (`TRAINING_AND_RESULTS_GUIDE.md`)](TRAINING_AND_RESULTS_GUIDE.md)**

## Current Status and Remaining Work

See [Apple Watch validation - 11 December 2026](WATCH_VALIDATION.md) for the
counted comparisons, orientation checks, provisional demo setup and Clemson
window rationale. These watch observations do not establish event accuracy.

| Area | Current Status | Next Step |
|---|---|---|
| Data pipeline | Acquisition, label validation, preprocessing and development splits are implemented. Saved audits are available. | Retain documented timestamp and participant identity limitations. |
| Gesture and meal research | Dataset training, model comparisons and evaluation outputs are saved. | Keep validation and model-selection decisions distinct from test reporting. |
| Personalization | Corrected seven-fold run (`fd1_personalization_cnn_7fold_foldnorm_v1`) and updated Q5 figure are complete using per-fold training-only normalization. | Include final fold-norm Q5 comparison and variance analysis in the final report and poster. |
| Apple Watch integration | Wrist Motion input and CSV, ZIP and JSONL replay are implemented; saved trials were compared across four models. | Independently verify physical axis alignment and identify timestamp gaps. |
| Real-watch trials | Counted trials from one wearer show hand/action dependence, misses and counting/classification errors. `rot90_noise` with original axes is the provisional right-hand demo configuration. | Annotate actual event intervals and negative periods before reporting precision, recall or false-positive rates. |
| Data augmentation | Rotation (`60°/90°/180°`) and sensor noise/bias/scale augmentation are integrated and evaluated; `fd1_cnn_causal_la1_rot90_noise` reached `0.790` test Bite F1 (`20.7` MAE, `0.788` int8). | Retain the tracked checkpoint; verify live performance independently after model selection. |
| Meal demo | Native Clemson P2016 pipeline check passed: 302 window scores matched direct inference. Real-watch meal accuracy remains unverified. | Validate a complete watch meal separately if making live meal-detection claims. |
| Dashboards | Separate local and hosted workflows and the updated local dashboard are implemented. The hosted API still listed five older gesture models on 11 December. | Deploy the intended revision and verify the selected model and watch flow end to end. |
| Software checks | 46 Python regression tests passed on 11 December; earlier hosted UI and local setup browser checks are documented separately. | Recheck relevant paths after functional changes. These tests do not measure recognition accuracy. |
| Poster and presentation | Experimental results and figures are available. | Agree on the poster direction and content, then prepare the final deliverables. |

Optional Q8, which involves inferring which hand is eating using both wrists together, is not implemented.

## Research Code and Evaluation

### Repository Structure

| Location | Purpose |
|---|---|
| `scripts/data/` | Dataset discovery, download, validation, preprocessing and normalization. |
| `scripts/train/models.py` | Gesture CNN, CNN-GRU, Transformer and Clemson EpisodeCNN architectures. |
| `scripts/train/train_fd1.py` | Gesture model training, including causal models, short look-ahead, rotation augmentation and class weighting. |
| `scripts/train/train_clemson.py` | Meal-window training and episode reconstruction. |
| `scripts/train/personalize_fd1.py` | Seven-fold personalization with training-only statistics per fold (`fd1_personalization_cnn_7fold_foldnorm_v1`). |
| `scripts/train/quantize_fd1.py` | Model quantization, checkpoint size and CPU inference measurements. |
| `scripts/train/analyze_clemson_meals.py` | Meal detection failure analysis and daily statistics. |
| `scripts/live/` | Unit and axis conversion, watch and phone parsing, replay, fixed-model runner and standalone dashboard setup. |
| `deploy/server/` | FastAPI session, push, replay and stop endpoints. |
| `deploy/firebase/` | Firebase access rules and related configuration. |
| `web/` | Hosted frontend with Firebase authentication and session history. |
| `config/` | Dataset splits, normalization statistics and live sensor profiles. |
| `results/runs/` | Experiment configurations, metrics and selected model checkpoints. |
| `results/data_audit/` | Dataset validation and preprocessing audits. |
| `results/figures/` | Experimental figures. |
| `tests/` | Software regression tests. |

### Reproduce Model Training

For complete Colab notebooks and step-by-step CLI commands to reproduce all KU Leuven, Clemson, rotation-robustness, quantization, and 7-fold Q5 personalization experiments, see **[`TRAINING_AND_RESULTS_GUIDE.md`](TRAINING_AND_RESULTS_GUIDE.md)**.

### Evaluation Methodology

Gesture events are reconstructed from per-sample model predictions using the saved minimum event duration and merge gap.

The dashboard displays the resulting event counts rather than applying a separate bite threshold.

Clemson uses window-level scores and start/end thresholds for eating episode reconstruction.

Gesture detection and meal detection are evaluated independently because the datasets have different annotation schemes and task definitions.

### Software Checks

Run the Python regression test suite from the repository root:

```powershell
python -m unittest discover -s tests -v
```

The suite checks:

- Apple Watch and phone input parsing.
- Sensor unit handling.
- Recording replay.
- Session finalization.
- Repeated stop requests.
- Inference using available gesture checkpoints.

Generated inputs establish software behavior. They do not establish recognition accuracy.

See [tests/README.md](tests/README.md) for additional information.

## Limitations and Data Handling

### Research Limitations

- KU Leuven and Clemson have different labels and are evaluated independently. The combined dashboard has no joint accuracy result.
- Controlled Apple Watch accuracy has not been established.
- Sensor placement, movement style and unfamiliar users may affect transfer from dataset recordings to live recordings.
- Source-to-target axis correspondence and target unit assumptions require independent validation.
- `config/live_profiles.json` retains `verified: false` for the model targets.
- The stream converter can repeat previous sensor values across timestamp gaps. Long gaps should be identified when evaluating recordings.
- Per-user Q5 adaptation shows high user-to-user variance (a few users degrade sharply when their initial eating bout is unrepresentative), and 5-minute head-only adaptation still overfits and degrades drinking recall.
- The Clemson development split assumes that recording IDs correspond to separate individuals, subject to the limitations of the available metadata.
- Dataset test performance does not establish equivalent performance during live deployment.

### Data Handling

- Keep raw and generated datasets outside Git.
- Keep personal live recordings outside Git.
- Keep credentials and environment files outside Git.
- Preserve raw source files.
- Record data transformations in reproducible code.
- Obtain consent before collecting recordings from participants.
- Use anonymized and aggregate demographic information for analysis.
- Track only selected final model checkpoints rather than every intermediate training checkpoint.

This project is a course research prototype. It does not provide clinical or nutritional advice.

## Data Preparation Reference

Detailed acquisition, validation and preprocessing instructions are provided below.

The demonstration can use the tracked checkpoints without downloading the research datasets.

<details>
<summary>Download, validate and preprocess KU Leuven and Clemson datasets</summary>

### Dataset 1 - KU Leuven FD-I

#### Purpose

KU Leuven FD-I is used for:

- Eating gesture detection.
- Bite counting.
- Eating versus drinking discrimination.
- Unseen-user evaluation.
- Few-shot personalization.
- Architecture comparison.
- Efficiency experiments.

The dataset contains wrist IMU recordings from both hands.

---

#### List Available Files

```powershell
python scripts/data/download_data.py --dataset kuleuven --list
```

Expected published files include:

```text
00_ReadMe.txt
FD-I.zip
FD-II.zip
FD1_7_fold_id_list.zip
MO.zip
```

The main required files for this project are:

```text
FD-I.zip
FD1_7_fold_id_list.zip
00_ReadMe.txt
```

---

#### Download the Dataset README

```powershell
python scripts/data/download_data.py --dataset kuleuven --file 00_ReadMe.txt
```

---

#### Download FD-I

```powershell
python scripts/data/download_data.py --dataset kuleuven --file FD-I.zip
```

The downloader verifies the official MD5 checksum after downloading the file.

---

#### Download the Published Participant Folds

```powershell
python scripts/data/download_data.py --dataset kuleuven --file FD1_7_fold_id_list.zip
```

The official folds are used for participant-independent evaluation.

---

#### Validated KU Leuven Results

The released FD-I label files have been validated against the dataset documentation.

Verified results:

```text
Participants:       34
Total duration:     251.70 hours
Eating gestures:    4568
Drinking gestures:  1100
Sampling rate:      64 Hz

Labels:
    0 = other
    1 = eating
    2 = drinking
```

The left-hand and right-hand label arrays have matching participant lengths.

No unexpected label values were found.

---

#### Validate FD-I Labels

After the label files are available under:

```text
data/raw/kuleuven/FD-I/
```

Run:

```powershell
python scripts/data/inspect_fd1_labels.py
```

The script generates:

```text
results/data_audit/fd1_summary.json
results/data_audit/fd1_participants.csv
```

These outputs confirm:

- Participant count.
- Recording duration.
- Eating gesture count.
- Drinking gesture count.
- Left/right alignment.
- Unexpected label values.

---

#### Preprocess FD-I Sensor Data

```powershell
python scripts/data/create_fd1_dev_split.py
python scripts/data/preprocess_fd1.py
python scripts/data/validate_fd1_processed.py
python scripts/data/compute_fd1_normalization.py
```

`preprocess_fd1.py` extracts the `X_*.pkl` and `Y_*.pkl` files from `FD-I.zip` if they are not already extracted.

Pipeline configuration:

```text
Split:
    By participant, seed 42
    24 training / 7 validation / 3 test

Wrists:
    Left and right wrists stored separately
    6 channels per wrist
    Wrist recordings are never merged

Sample rate:
    64 Hz -> 16 Hz
    scipy resample_poly for sensor data
    Labels retain every fourth sample

Windows:
    60 seconds
    30-second stride
    50% overlap
    960 x 6 per window

Normalization:
    Per-channel mean and standard deviation
    Computed from training participants only
```

Generated files:

```text
config/fd1_dev_split.json
config/fd1_normalization.json
data/processed/kuleuven_fd1/participants/{train,validation,test}/participant_XX_{L,R}.npz
data/processed/kuleuven_fd1/windows.csv
results/data_audit/fd1_preprocessing_summary.json
results/data_audit/fd1_processed_validation.json
```

Each `.npz` file contains the full recording:

```text
X: float32 [samples, 6]
y: uint8   [samples]
```

`windows.csv` indexes the windows using their start and end samples, avoiding duplicate storage of overlapping windows.

Validated results:

```text
Participant/wrist files:  68 (34 x 2)
Windows:                  60,310

Training windows:         42,788
Validation windows:       12,100
Test windows:             5,422

Label distribution:
    Other:                approximately 98.8%
    Eating:               approximately 0.8-0.9%
    Drinking:             approximately 0.3-0.35%

NaN/Inf values:           none
```

The class imbalance is preserved in the prepared data and addressed during training.

The seven official FD-I folds from `FD1_7_fold_id_list.zip` are stored in:

```text
config/fd1_folds.json
```

These folds are used for Q5 cross-personalization experiments.

The separate development split described above is used for architecture tuning and held-out testing.

---

#### KU Leuven Limitation

FD-I contains gesture-level eating and drinking labels but does not release an independent meal start/end annotation file.

Therefore, KU Leuven is not used as the primary source for eating episode boundary evaluation.

That task is handled using Clemson All-day.

---

### Dataset 2 - Clemson All-day

#### Purpose

Clemson All-day is used for:

- Full-day eating episode detection.
- Meal and snack interval prediction.
- False-positive evaluation during everyday activities.

The transformed data contain six wrist-motion channels at 15 Hz.

---

#### List Required Clemson Files

```powershell
python scripts/data/download_data.py --dataset clemson_allday --list
```

Expected output:

```text
ground_truth
transformed
demographics
```

These aliases correspond to:

```text
ground_truth -> EVENTfiles.zip
transformed  -> SHMfiles.zip
demographics -> ShimmerDemographics.xlsx
```

---

#### Download Ground Truth

```powershell
python scripts/data/download_data.py --dataset clemson_allday --file ground_truth
```

Downloaded file:

```text
data/raw/clemson_allday/EVENTfiles.zip
```

---

#### Download Demographics

```powershell
python scripts/data/download_data.py --dataset clemson_allday --file demographics
```

Downloaded file:

```text
data/raw/clemson_allday/ShimmerDemographics.xlsx
```

---

#### Download Transformed Sensor Data

```powershell
python scripts/data/download_data.py --dataset clemson_allday --file transformed
```

This downloads approximately 4.56 GB to:

```text
data/raw/clemson_allday/SHMfiles.zip
```

The Clemson downloader records a SHA-256 checksum in the metadata manifest.

---

### Clemson Ground-Truth Validation

The public ground-truth archive has been validated.

Verified results:

```text
Recording files:        354
Eating-event rows:      1133
Eating-event duration:  265.24 hours
```

Validation results:

```text
Missing START markers:    0
Missing END markers:      0
Malformed markers:        0
Malformed events:         0
Nonpositive intervals:    0
Out-of-bounds intervals:  0
Overlapping events:       0
```

One recording ID, `P2484`, is not present in the demographics workbook.

It is retained rather than silently removed.

---

### Clemson Timestamp Handling

Some Clemson files use timestamps such as:

```text
2015-10-29 24:12:41
```

This corresponds to:

```text
2015-10-30 00:12:41
```

The preprocessing code handles this automatically.

Raw source files are never modified.

---

### Inspect Clemson Ground Truth

Inspect the structure of the released event archive:

```powershell
python scripts/data/inspect_clemson_allday.py
```

The script checks:

- File count.
- Participant and recording IDs.
- Event-file structure.
- Demographics structure.
- Basic metadata consistency.

---

### Marker Audit

A marker-specific inspection script is also available:

```powershell
python scripts/data/inspect_clemson_event_markers.py
```

This script was used to verify inconsistent whitespace in Clemson `START` and `END` lines.

It is primarily a validation and debugging utility.

---

### Preprocess Clemson Events

```powershell
python scripts/data/preprocess_clemson_events.py
```

This converts the raw text event files into normalized tables.

Generated files:

```text
data/processed/clemson_allday/events.csv
data/processed/clemson_allday/recordings.csv
```

Validation results are saved to:

```text
results/data_audit/clemson_events_validation.json
```

---

### Clemson Processed Files

#### `events.csv`

Contains one row per eating event.

Important fields include:

```text
recording_id
event_number
event_type
event_start
event_end
start_offset_seconds
end_offset_seconds
duration_seconds
location
seconds_status
social_context
food
activity
```

The offset fields represent time relative to the start of the corresponding recording.

These offsets are mapped to sensor samples in the Clemson preprocessing pipeline.

At 15 Hz:

```text
sample_index = round(time_offset_seconds * 15)
```

This mapping has been checked against the transformed sensor files.

---

#### `recordings.csv`

Contains one row per all-day recording.

Important fields include:

```text
recording_id
recording_start
recording_end
recording_duration_seconds
event_count
```

---

### Clemson Sensor Validation and Alignment

```powershell
python scripts/data/inspect_clemson_sensors.py
python scripts/data/validate_clemson_alignment.py
```

`inspect_clemson_sensors.py` checks the `.shm` file layout.

`validate_clemson_alignment.py` matches every eating event to its corresponding sensor recording.

Verified results:

```text
Sensor files:
    354
    One per recording
    No missing or extra IDs

Layout:
    Little-endian float32
    6 channels per sample
    15 Hz

Channels:
    linear_acc_x
    linear_acc_y
    linear_acc_z
    gyro_yaw
    gyro_pitch
    gyro_roll

Total sensor time:
    4,704 hours

Events inside sensor data:
    1,132 of 1,133
```

Known issues are preserved in the audit outputs rather than hidden:

- `P2055` event 2 (Lunch) ends 0.27 seconds after the sensor recording ends. Preprocessing clips the event to the available sensor length.
- In 117 recordings, the sensor data are shorter than the START/END log. The median difference is 0.2 seconds.
- In a few recordings, the event log is approximately one day longer than the sensor data.
- For example, `P2154` differs by 86,400.7 seconds and `P2118` by 94,739 seconds.
- These discrepancies appear consistent with date errors in the event logs. All events in these recordings still fall inside the available sensor data.

These differences remain documented in the alignment audits. The original source logs are preserved.

Generated files:

```text
results/data_audit/clemson_sensor_archive.json
results/data_audit/clemson_alignment_summary.json
results/data_audit/clemson_recording_alignment.csv
results/data_audit/clemson_event_alignment.csv
```

---

### Clemson Model-Ready Preprocessing

```powershell
python scripts/data/create_clemson_dev_split.py
python scripts/data/preprocess_clemson.py
python scripts/data/validate_clemson_processed.py
python scripts/data/compute_clemson_normalization.py
```

`create_clemson_dev_split.py` only requires the tracked `clemson_recording_alignment.csv` file.

Its output is already committed:

```text
config/clemson_dev_split.json
```

The other three scripts require `SHMfiles.zip` and `events.csv`.

Pipeline configuration:

```text
Split:
    By recording ID, seed 42
    248 training / 53 validation / 53 test
    Approximately 70/15/15

Sample rate:
    15 Hz
    No resampling

Labels:
    1 = inside a logged eating event
    0 = otherwise

Event handling:
    Overlapping events are merged
    Events are clipped to the sensor recording length

Windows:
    6 minutes (5,400 samples)
    3-minute stride
    50% overlap

Normalization:
    Per-channel mean and standard deviation
    Computed from training recordings only
```

Each Clemson recording ID corresponds to one recording, and the demographics workbook does not provide an additional participant identity key.

The split therefore assumes one recording ID per person.

If the same individual was recorded under two different IDs, that individual could appear in more than one split.

Recordings shorter than six minutes produce no windows. These recordings are listed in the preprocessing summary.

Generated files:

```text
config/clemson_dev_split.json
config/clemson_normalization.json
data/processed/clemson_allday/recordings/{train,validation,test}/PXXXX.npz
data/processed/clemson_allday/windows.csv
results/data_audit/clemson_preprocessing_summary.json
results/data_audit/clemson_processed_validation.json
```

`validate_clemson_processed.py` checks:

- File count and split folders.
- Array shapes and data types.
- Sample counts against the alignment audit.
- NaN and infinite values.
- Label correspondence with `events.csv`.
- Window length and stride.
- Per-recording window counts.
- Eating counts in `windows.csv`.

The full processed output is approximately 6 GB.

---

### Metadata and Checksums

Download metadata is stored under:

```text
data/metadata/
```

Examples include:

```text
kuleuven_dataverse.json
clemson_allday_files.json
clemson_allday_downloads.json
```

These files are useful for:

- Recording official dataset URLs.
- Confirming dataset versions.
- Recording published checksums.
- Recording locally generated SHA-256 hashes.
- Verifying reproducibility across team members.

---

### Validation Outputs

Lightweight validation results are stored under:

```text
results/data_audit/
```

Examples include:

```text
fd1_summary.json
fd1_participants.csv
fd1_preprocessing_summary.json
fd1_processed_validation.json
clemson_allday_structure.json
clemson_event_marker_audit.json
clemson_events_validation.json
clemson_sensor_archive.json
clemson_alignment_summary.json
clemson_recording_alignment.csv
clemson_event_alignment.csv
clemson_preprocessing_summary.json
clemson_processed_validation.json
```

These files are small enough to track in Git and provide evidence that the dataset assumptions were checked against the actual released files.

---

### Reproducing Phase 1 from a Clean Clone

A team member starting from a clean repository clone should follow the steps below in order.

#### Step 1 - Set Up the Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

#### Step 2 - Inspect Dataset Sources

```powershell
python scripts/data/download_data.py --dataset kuleuven --list
python scripts/data/download_data.py --dataset clemson_allday --list
```

#### Step 3 - Download KU Leuven Files

```powershell
python scripts/data/download_data.py --dataset kuleuven --file 00_ReadMe.txt
python scripts/data/download_data.py --dataset kuleuven --file FD-I.zip
python scripts/data/download_data.py --dataset kuleuven --file FD1_7_fold_id_list.zip
```

#### Step 4 - Download Clemson Files

```powershell
python scripts/data/download_data.py --dataset clemson_allday --file ground_truth
python scripts/data/download_data.py --dataset clemson_allday --file demographics
python scripts/data/download_data.py --dataset clemson_allday --file transformed
```

#### Step 5 - Validate Clemson Labels

```powershell
python scripts/data/inspect_clemson_allday.py
python scripts/data/preprocess_clemson_events.py
```

#### Step 6 - Validate Clemson Sensors and Alignment

```powershell
python scripts/data/inspect_clemson_sensors.py
python scripts/data/validate_clemson_alignment.py
```

#### Step 7 - Build Model-Ready Clemson Data

```powershell
python scripts/data/create_clemson_dev_split.py
python scripts/data/preprocess_clemson.py
python scripts/data/validate_clemson_processed.py
python scripts/data/compute_clemson_normalization.py
```

#### Step 8 - Validate KU Leuven Labels

After extracting the required FD-I label files:

```powershell
python scripts/data/inspect_fd1_labels.py
```

#### Step 9 - Build Model-Ready KU Leuven Data

```powershell
python scripts/data/create_fd1_dev_split.py
python scripts/data/preprocess_fd1.py
python scripts/data/validate_fd1_processed.py
python scripts/data/compute_fd1_normalization.py
```

Both processed-data validation scripts stop with an error and report every detected problem.

A successful validation run ends with:

```text
VALIDATION PASSED
```

---

</details>

## Course Deliverables

The final project package includes:

- Reproducible source code and data preparation pipelines.
- Saved experiment configurations and evaluation results.
- Selected trained model checkpoints.
- Experimental figures and comparative analysis.
- A research poster.
- A working demonstration and backup demonstration recording.
- A team presentation.
- Documentation of research limitations and outstanding work.

Submission format and timing must be confirmed against the current course brief.

Generative AI assistance should be acknowledged in accordance with the course policy.
