# CMPS 364 - Eating Behavior Detection

Course project for Advanced Machine Learning at the American University of Beirut (AUB).

This project uses wrist accelerometer and gyroscope data to address two complementary tasks:

- **Gesture detection:** detecting individual eating and drinking gestures using the KU Leuven FD-I dataset.
- **Eating episode detection:** detecting complete eating episodes using the Clemson All-day dataset.

The models are trained and evaluated separately. Integration with Sensor Logger enables inference on previously recorded sensor data and live wrist movements using a smartphone or Apple Watch.

**Team:** Jessy Karamaoun, Hikmat Audi, Youssef Shawwa, and Ali Deeb.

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

Development-split normalization is computed exclusively from training data. Q5 now calculates normalization independently from each fold's training recordings. A corrected seven-fold run is still needed before its results can be considered final.

## Local Demo

Run all commands from the **repository root**, which contains `scripts/`, `web/` and `requirements.txt`.

### Installation

Create and activate a Python virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If an environment already exists, activate it before running the commands below.

The local dashboard is served by the Python runner and does not require Firebase authentication or access to the hosted API.

### Choose Device and Models in the Browser

```powershell
python scripts/live/run_live.py --setup --listen 8000 --ui 8050
```

Open [localhost:8050](http://localhost:8050/).

1. Choose **Phone** or **Apple Watch via iPhone**.
2. Select a **gesture model**.
3. Optionally select a **meal model** (Off by default).
4. Select **Start recording**.
5. Enable Sensor Logger HTTP Push using the address displayed on the dashboard.

Only locally available tracked checkpoints appear in the model selectors.

Stop Sensor Logger, then select **Stop recording** to finalize the counts.

The selectors unlock after the session ends, allowing a new session with another device or model. Models cannot be changed during an active session.

The local HTTP Push address remains the same between sessions. The six-minute meal detection warm-up restarts with every new session.

Add `--save session.jsonl` to retain the raw pushed messages:

```powershell
python scripts/live/run_live.py --setup --listen 8000 --ui 8050 --save session.jsonl
```

Setup mode creates a unique filename for each session using the provided filename as a prefix.

The standalone mode runs entirely on the laptop, without Firebase or a Render connection. It shares the existing inference and session classes with the API but does not contact the deployed API.

The following commands also support fixed model and device arguments, as well as recording replay.

### Apple Watch via iPhone

1. Connect the laptop and paired iPhone to the same Wi-Fi network.
2. Wear the Apple Watch on the hand being used to eat or drink.
3. Start the listener:

   ```powershell
   python scripts/live/run_live.py --gesture-run fd1_cnn_causal_la1_rot90 --profile sensor_logger --sensor-source watch --listen 8000 --ui 8050 --show-stream 2 --save watch-session.jsonl
   ```

4. Open [localhost:8050](http://localhost:8050/) on the laptop.
5. Copy the **HTTP Push address printed in the terminal**, such as `http://192.168.1.20:8000/`, into Sensor Logger on the iPhone.
6. In Sensor Logger, enable:
   - **Wrist Motion**
   - **Standardise Units & Frames**
   - **HTTP Push**
7. Open Sensor Logger on the paired Apple Watch and start recording from the iPhone with the watch connected.
8. Move the watch while keeping the phone still. Confirm that both sensor charts respond before demonstrating bites and sips.

The dashboard URL and HTTP Push URL serve different purposes:

| Address | Purpose |
|---|---|
| `http://localhost:8050/` | Local visualization dashboard |
| `http://<laptop-ip>:8000/` | Sensor Logger HTTP Push endpoint |

The command requires the `rot90` checkpoint to be present in the current checkout.

Use `fd1_cnn_causal_la1_rot180` if only that checkpoint is available.

The 90° and 180° settings describe training augmentation. They do not instruct the user to physically rotate the watch by those angles.

The first `Ctrl+C` ends the stream and prints the final counts. The dashboard remains open. A second `Ctrl+C` closes the runner.

The `--save` argument records pushed messages for replay. Use a different filename for each recording because the fixed-model listener appends to an existing file.

### Phone Sensors

Use the same Wi-Fi and HTTP Push configuration, with the following Sensor Logger options enabled:

- Accelerometer
- Gravity
- Gyroscope
- Standardise Units & Frames
- HTTP Push

Select phone input explicitly:

```powershell
python scripts/live/run_live.py --gesture-run fd1_cnn_causal_la1_rot90 --profile sensor_logger --sensor-source phone --listen 8000 --ui 8050 --show-stream 2 --save phone-session.jsonl
```

For a wrist-motion demonstration, the phone's movement should approximate the movement of the eating wrist. Handheld phone movements may differ from those represented in the training data.

### Replay a Recording

Replay saved Apple Watch HTTP Push messages:

```powershell
python scripts/live/run_live.py --gesture-run fd1_cnn_causal_la1_rot90 --profile sensor_logger --sensor-source watch --replay watch-session.jsonl --speed 1 --ui 8050
```

An Apple Watch export can also be replayed by replacing the JSONL path with `WristMotion.csv` or its Sensor Logger ZIP archive.

Phone exports require accelerometer, gyroscope and gravity data. Select `--sensor-source phone` when replaying these files.

### Meal Model

Meal detection is optional.

Add the following argument to a runner command:

```text
--meal-run clemson_cnn_pw_none
```

The first estimate requires **six minutes of sensor data**, with subsequent estimates generated every three minutes.

A short bite or sip demonstration does not establish meal detection performance.

The repository contains Clemson dataset evaluation results and software checks of the live inference path.

Controlled Clemson replays and real-watch meal detection have not yet been validated in the current demonstration setup.

### Troubleshooting

If no readings appear:

- Confirm that HTTP Push is enabled and uses the current listener address, including its port.
- For local streaming, keep the laptop and iPhone on the same network.
- Allow Python through the Windows firewall if prompted.
- For Apple Watch input, confirm that Wrist Motion is recording and that the watch is connected to its paired iPhone.
- Small movements in a stationary phone's charts do not establish that watch data is arriving.
- Keep the listener running.
- Check terminal error messages for missing sensor vectors or incorrect units.
- Confirm that the selected sensor source matches the recording device.

## Hosted Dashboard

The hosted application uses a Vercel frontend, a Render API and Firebase authentication and session history.

| Component | URL |
|---|---|
| Hosted Dashboard | [bite-monitor.vercel.app](https://bite-monitor.vercel.app/) |
| Backend API | [bite-monitor-api.onrender.com](https://bite-monitor-api.onrender.com/) |

The hosted dashboard operates separately from the standalone local runner.

### Start a Hosted Session

1. Sign in to the hosted dashboard.
2. Choose the device and gesture model.
3. Choose whether to enable meal detection.
4. Select **Start listening**.
5. Copy the full session-specific HTTP Push URL into Sensor Logger on the iPhone.
6. Enable HTTP Push.
7. Configure the appropriate sensors:
   - **Apple Watch:** Wrist Motion and Standardise Units & Frames.
   - **Phone:** Accelerometer, Gravity, Gyroscope and Standardise Units & Frames.
8. Start recording.
9. Check the sensor charts before demonstrating movements.
10. Select **Stop and save** when finished.

The completed session summary appears in History.

Each hosted session has its own HTTP Push URL.

The available models depend on the deployed backend. Updating the local repository does not automatically deploy a new model.

The current local dashboard redesign requires review and deployment before it appears on the hosted site.

### Frontend Configuration

`web/build-config.cjs` generates the ignored `web/firebase-key.js` file from the `FIREBASE_API_KEY` environment variable.

For a local frontend build, keep the value in `web/.env` and run the following command from the repository root:

```powershell
node --env-file=web/.env web/build-config.cjs
```

Vercel uses `web/vercel.json`, with `web/` configured as the project root and `FIREBASE_API_KEY` set in the deployment environment.

Keep `.env` files and generated key files out of Git.

Firebase client configuration is delivered to browsers. Access to saved session history is governed by Firebase authentication and the rules defined in:

```text
deploy/firebase/firestore.rules
```

The Python-served local dashboard does not require this frontend build.

To run a separate development API:

```powershell
python -m uvicorn deploy.server.app:app --host 0.0.0.0 --port 8000
```

Run this command from the repository root.

Only one service should use port 8000 at a time: either the standalone runner or the development API.

## Models and Saved Results

Seven selected `best.pt` checkpoints are tracked under:

```text
results/runs/
```

These consist of six gesture models and one Clemson meal model.

Their sizes and checksums are recorded in:

[results/final_model_checkpoints.json](results/final_model_checkpoints.json)

Other experiment folders may contain only configurations and evaluation results.

### KU Leuven Gesture Models

The following table reports **event-level F1 scores** from the saved development test results.

These scores do not represent real-world Apple Watch accuracy.

| Model | Run | Bite F1 | Sip F1 | Look-ahead |
|---|---|---:|---:|---:|
| CNN-GRU | `fd1_cnn_gru_cw_none` | 0.817 | 0.834 | 15 s |
| Dilated CNN | `fd1_cnn_cw_none` | 0.776 | 0.837 | 7.875 s |
| Causal CNN | `fd1_cnn_causal_cw_none` | 0.751 | 0.787 | 0 s |
| Causal CNN, 90° augmentation | `fd1_cnn_causal_la1_rot90` | 0.773 | 0.772 | 1 s |
| Causal CNN, 180° augmentation | `fd1_cnn_causal_la1_rot180` | 0.695 | 0.736 | 1 s |
| Transformer | `fd1_transformer_cw_none` | 0.623 | 0.654 | 15 s |

Look-ahead represents the amount of future sensor context available to the model.

Actual display delay also includes batching, processing and event finalization.

The API currently defaults to `fd1_cnn_causal_la1_rot180`. The `rot90` model can be selected when its checkpoint is deployed.

The CNN-GRU achieves:

| Metric | Value |
|---|---:|
| Bite-count MAE per test participant | 22.0 |
| Eating-speed MAE | 0.86 bites/minute |

These development-test results cover three participants. They should not be interpreted as a broad estimate of performance on new Apple Watch users.

### Rotation Experiments

Training augmentation applies the same random three-dimensional rotation to the accelerometer and gyroscope channels before normalization.

Validation and test inputs remain unchanged during ordinary scoring.

A separate rotation stress experiment deliberately rotates validation recordings to evaluate sensitivity to sensor orientation.

Selected validation **bite event F1** scores from [rotation_stress_validation.json](results/rotation_stress_validation.json):

| Run | 0° | 45° | 90° | 180° |
|---|---:|---:|---:|---:|
| `fd1_cnn_causal_cw_none` | 0.734 | 0.300 | 0.009 | 0.034 |
| `fd1_cnn_causal_la1_rot90` | 0.764 | 0.722 | 0.644 | 0.148 |
| `fd1_cnn_causal_la1_rot180` | 0.714 | 0.687 | 0.642 | 0.595 |

The stress experiment supports a finding regarding orientation sensitivity. It does not establish the cause of missed bites in a particular Apple Watch trial.

### Sensor Noise Augmentation

Training and stress validation support reproducible Gaussian sensor noise, per-window sensor bias and per-channel scale error. These values are multiples of the training split's per-channel standard deviations:

```text
--noise-std 0.1
--bias-std 0.05
--scale-std 0.02
```

Train the causal 90-degree model with rotation and mixed noise:

```powershell
python scripts/train/train_fd1.py --model cnn --causal --lookahead-seconds 1 --rotate-degrees 90 --noise-std 0.1 --bias-std 0.05 --scale-std 0.02 --class-weight none --lr 5e-4 --dropout 0.2 --epochs 30 --patience 7 --run-name fd1_cnn_causal_la1_rot90_noise
```

Stress the resulting checkpoint under combined orientation and noise perturbations:

```powershell
python scripts/train/rotation_stress_fd1.py fd1_cnn_causal_la1_rot90_noise --split validation --angles 0 15 30 45 60 90 180 --repeats 2 --noise-std 0.1 --bias-std 0.05 --scale-std 0.02 --output-name noise_stress_validation
```

### Clemson Meal Model

The selected Clemson model is:

```text
clemson_cnn_pw_none
```

Saved test results:

| Metric | Value |
|---|---:|
| Episode F1 | 0.694 |
| Detected logged episodes | 118/165 |
| False alarms per 24 hours | 1.94 |
| Mean start boundary error | 4.1 minutes |
| Mean end boundary error | 6.5 minutes |
| Daily meal-count MAE | 1.02 |
| Daily eating-time MAE | 25.9 minutes |

Short eating episodes are more difficult to detect:

| Episode Duration | Detection Rate |
|---|---:|
| Under 5 minutes | 45.5% |
| At least 30 minutes | 85.7% |

Subgroup results with few examples, including the left-handed group with 12 eating events, remain exploratory.

### Efficiency and Personalization

The saved quantization experiments reduce CNN checkpoint sizes from approximately 0.87 MB to 0.27 MB.

For the `rot90` model:

| Precision | Test Bite F1 |
|---|---:|
| float32 | 0.773 |
| int8 | 0.769 |

CPU inference timings were measured on the experiment machine.

The models run on the laptop or server. Inference performance on Apple Watch hardware has not been measured.

The seven-fold personalization outputs cover all 34 KU Leuven participants and compare adaptation using 0, 1, 2 and 5 minutes of labelled data.

Selected saved results:

| Configuration | Average Bite F1 |
|---|---:|
| Base model without adaptation | 0.791 |
| Head-only adaptation using 5 minutes of labelled data | 0.708 |

**These Q5 results remain provisional.**

The existing scores were generated using development-split normalization. `personalize_fd1.py` now calculates statistics from each fold's training recordings and keeps them fixed for base training, adaptation and scoring.

Run the corrected seven-fold experiment under a new run name before updating these scores or the Q5 poster figure. Keep the original artifacts for comparison.

### Additional Results

See the following files for original experiment summaries, figures and analysis:

- [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md)
- [results_analysis.ipynb](results_analysis.ipynb)

Some older narrative in these files predates the Apple Watch integration and the latest rotation experiments.

The individual experiment run files are the source for the numerical results reported above.

### Rerun Q5 with Corrected Normalization

After the fix is on `main`, a teammate with the processed FD-I data and a GPU can run all seven official folds:

```bash
python scripts/train/personalize_fd1.py --model cnn --class-weight none --epochs 10 --batch-size 64 --lr 0.001 --adapt-epochs 30 --adapt-lr-head 0.001 --adapt-lr-all 0.0001 --budgets 1 2 5 --modes head all --seed 42 --device cuda --run-name fd1_personalization_cnn_7fold_foldnorm_v1
```

Omitting `--folds` runs all seven. Enable a GPU in Colab before using `--device cuda`. The command keeps the existing training/adaptation settings and uses a new name to preserve previous results. A nonempty run folder is rejected; choose a fresh name rather than overwriting it.

For each fold, the script excludes held-out participants from normalization, counts each complete training recording once, and saves `fold_0/normalization.json` through `fold_6/normalization.json`. Each file records the training and held-out participant IDs, file list, sample count, mean and standard deviation. The same statistics are used for base training, adaptation and scoring.

Share `config.json`, `personalization.json` and the seven `fold_*/normalization.json` files from `results/runs/fd1_personalization_cnn_7fold_foldnorm_v1/`. Preserve the original `fd1_personalization_cnn_7fold` results and update the Q5 figure only after reviewing the corrected run.

Run the Q5 software checks without the real dataset or a full GPU training job:

```powershell
python -m unittest discover -s tests -p test_q5_normalization.py -v
```

These checks include a tiny synthetic CPU training/adaptation/scoring run. All 42 regression tests passed when preparing the correction; the full dataset retraining has not been run.

## Current Status and Remaining Work

| Area | Current Status | Next Step |
|---|---|---|
| Data pipeline | Acquisition, label validation, preprocessing and development splits are implemented. Saved audits are available. | Retain documented timestamp and participant identity limitations. |
| Gesture and meal research | Dataset training, model comparisons and evaluation outputs are saved. | Keep validation and model-selection decisions distinct from test reporting. |
| Personalization | Fold-specific normalization is corrected; the existing seven-fold scores use the old preprocessing. | Run the corrected seven-fold experiment. |
| Apple Watch integration | Live Wrist Motion input and CSV, ZIP and JSONL replay are implemented. | Compare `rot90` and `rot180` using the same labelled watch recordings. |
| Real-watch trials | Sips were detected during initial trials, but bite detection was inconsistent. | Systematically evaluate utensils, hands, resting periods and false positives. |
| Data augmentation | Rotation augmentation is implemented and evaluated. Noise and gain augmentation have been drafted separately. | Evaluate additional augmentation strategies and integrate them only after validation. |
| Meal demo | Model loading and generated-stream API checks pass. | Validate using a labelled Clemson replay before making live accuracy claims. |
| Dashboards | Separate local and hosted workflows, light/dark mode, three original charts and connection instructions are available. | Review the local dashboard design before committing or deploying it. |
| Software checks | 42 Python regression tests, hosted UI browser checks and the local setup browser flow passed during integration review. | Recheck relevant paths after functional changes. These tests do not measure recognition accuracy. |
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
| `scripts/train/personalize_fd1.py` | Seven-fold personalization with training-only statistics per fold. Corrected results are pending. |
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

Train on the prepared datasets using a **new run name** to avoid overwriting existing experiment outputs.

Example: reproduce the causal CNN with one-second look-ahead and 90-degree rotation augmentation.

```powershell
python scripts/train/train_fd1.py --model cnn --causal --lookahead-seconds 1 --rotate-degrees 90 --class-weight none --lr 5e-4 --dropout 0.2 --epochs 30 --patience 7 --run-name reproduce_rot90
```

Example: reproduce the Clemson meal model.

```powershell
python scripts/train/train_clemson.py --pos-weight none --run-name reproduce_clemson
```

Use validation data for model and threshold selection.

Add `--eval-test` only after those decisions are fixed.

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
- Existing Q5 scores predate the normalization correction. The corrected seven-fold run is still pending.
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
