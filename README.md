# CMPS 364 â€” Eating Behavior Detection

Course project for Advanced Machine Learning at the American University of Beirut.

We use wrist accelerometer and gyroscope data for two tasks: detecting individual eating/drinking gestures with KU Leuven FD-I, and detecting complete eating episodes with Clemson All-day. The models are trained and evaluated separately. A Sensor Logger connection lets us run them on recordings or live wrist movement.

Team: Jess, Hikmat, Youssef and Ali.

- [Run the local demo](#local-demo)
- [Use the hosted dashboard](#hosted-dashboard)
- [Models and saved results](#models-and-saved-results)
- [Current status and remaining work](#current-status-and-remaining-work)
- [Research code and evaluation](#research-code-and-evaluation)
- [Data preparation reference](#data-preparation-reference)

## Data

| Dataset | Labels and purpose | Preparation |
|---|---|---|
| KU Leuven FD-I | Video-labelled eating, drinking and other movements from 34 participants wearing sensors on both wrists; used for gesture detection, bite counting and eating speed | 64 Hz downsampled to 16 Hz; wrists processed separately; 60-second windows with 30-second stride |
| Clemson All-day | Logged eating periods across 354 recordings from 351 participants; used for episode detection and daily totals | 15 Hz; six-minute windows with three-minute stride |

KU Leuven's development split has 24 training, 7 validation and 3 test participants. Both wrists of a participant stay together. Clemson uses 248/53/53 recording IDs; its metadata does not provide a separate identity key to establish whether a person has multiple recording IDs.

Development-split normalization is computed from training data. The separate seven-fold personalization experiment needs fold-specific normalization corrected before its results are treated as final.

## Local demo

Run commands from the **repository root**, the folder containing `scripts`, `web` and `requirements.txt`.

### Install once

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For an existing environment, activate it before running the commands below. This local dashboard is served by the Python runner and needs no Firebase sign-in or hosted API.

### Choose device and models in the browser

```powershell
python scripts/live/run_live.py --setup --listen 8000 --ui 8050
```

Open [localhost:8050](http://localhost:8050/). Choose **Phone** or **Apple Watch via iPhone**, a **gesture model**, and an optional **meal model** (Off by default). Only locally available tracked checkpoints appear. Select **Start recording**, then enable Sensor Logger HTTP Push to the address shown on the page.

Stop Sensor Logger, then select **Stop recording** to finalize the counts. The selectors unlock so you can start a fresh session with another device or model. A running session cannot change models, and the local push address stays the same between sessions. The six-minute meal warm-up begins again when a new session starts.

Add `--save session.jsonl` to keep the raw pushed messages. Setup mode creates a unique filename for each session, using that name as a prefix. The standalone mode runs fully on the laptop, without Firebase or a Render connection. It shares the existing inference/session classes with the API; it does not contact the deployed API.

The commands below still run with fixed model/device arguments and support replay as before.

### Apple Watch via iPhone

1. Connect the laptop and paired iPhone to the same Wi-Fi. Wear the watch on the hand being used to eat or drink.
2. Start the listener:

   ```powershell
   python scripts/live/run_live.py --gesture-run fd1_cnn_causal_la1_rot90 --profile sensor_logger --sensor-source watch --listen 8000 --ui 8050 --show-stream 2 --save watch-session.jsonl
   ```

3. Open [localhost:8050](http://localhost:8050/) on the laptop. Copy the **HTTP Push address printed in the terminal**, such as `http://192.168.1.20:8000/`, into Sensor Logger on the iPhone. The dashboard address and push address have different purposes.
4. In Sensor Logger, enable **Wrist Motion**, **Standardise Units & Frames**, and **HTTP Push**. Open Sensor Logger on the paired watch and start recording from the iPhone with the watch connected.
5. Move the watch while keeping the phone still. Check that both sensor charts respond before demonstrating bites and sips.

The command requires the rot90 checkpoint in the current checkout. Use `fd1_cnn_causal_la1_rot180` if only that checkpoint is available. The 90Â°/180Â° settings describe training augmentation; they do not instruct the user to rotate the watch by that angle.

The first Ctrl+C ends the stream and prints the final counts. The dashboard stays open; a second Ctrl+C closes the runner. `--save` records the pushed messages for replay. Use a different filename for each recording: the listener appends to an existing file.

### Phone sensors

Use the same Wi-Fi and HTTP Push setup, with **Accelerometer**, **Gravity**, **Gyroscope** and **Standardise Units & Frames** enabled. Select phone input explicitly:

```powershell
python scripts/live/run_live.py --gesture-run fd1_cnn_causal_la1_rot90 --profile sensor_logger --sensor-source phone --listen 8000 --ui 8050 --show-stream 2 --save phone-session.jsonl
```

Secure the phone to the eating wrist for a wrist-motion demonstration. Handheld phone movements can differ from those in the training data.

### Replay a recording

Replay saved watch pushes:

```powershell
python scripts/live/run_live.py --gesture-run fd1_cnn_causal_la1_rot90 --profile sensor_logger --sensor-source watch --replay watch-session.jsonl --speed 1 --ui 8050
```

A watch export can be replayed by replacing the JSONL path with `WristMotion.csv` or its Sensor Logger ZIP. Phone exports need accelerometer, gyroscope and gravity data; select `--sensor-source phone` for those files.

### Meal model

Meal detection is optional. Add `--meal-run clemson_cnn_pw_none` to a runner command to enable it. The first estimate needs **six minutes of sensor data**, with another estimate every three minutes. A short bite/sip demonstration does not establish meal-detection performance.

The repository contains Clemson dataset results and software checks of the live path. Controlled Clemson replays and real-watch meal detection have not been validated in our current demo setup.

### If no readings appear

- Confirm that HTTP Push is enabled and uses the current listener address, including its port.
- For local streaming, keep the laptop and iPhone on the same network and allow Python through the firewall if Windows asks.
- For watch input, confirm that Wrist Motion is recording and the watch is connected to its paired iPhone. Small movements in a stationary phone's charts do not establish that watch data is arriving.
- Keep the listener running. Check its error messages for missing vectors or incorrect units.

## Hosted dashboard

The [hosted dashboard](https://bite-monitor.vercel.app/) uses the [Render API](https://bite-monitor-api.onrender.com/) and Firebase sign-in/history. It operates separately from the local runner.

1. Sign in, choose the device and gesture model, and choose whether to include meal detection.
2. Select **Start listening**. Copy that session's full HTTP Push URL into Sensor Logger on the iPhone and enable pushing.
3. For Apple Watch, enable Wrist Motion and Standardise Units & Frames, then start recording with the paired watch connected. For phone input, enable Accelerometer, Gravity and Gyroscope instead.
4. Check the sensor charts, then demonstrate the movements. Select **Stop and save** when finished; the session summary appears in History.

Each hosted session has its own push URL. The models listed there depend on the deployed backend; a local code update does not deploy a new model. The current local dashboard redesign also needs review and deployment before it appears on the hosted site.

### Frontend configuration

`web/build-config.cjs` generates the ignored `web/firebase-key.js` from `FIREBASE_API_KEY`. For a local frontend build, keep the value in `web/.env` and run this **from the repository root**:

```powershell
node --env-file=web/.env web/build-config.cjs
```

Vercel uses `web/vercel.json` with `web` as the project root and `FIREBASE_API_KEY` set in its environment. Keep `.env` and generated key files out of Git. Firebase client configuration is delivered to browsers; access to saved history is governed by authentication and `deploy/firebase/firestore.rules`.

The Python-served local dashboard does not require this frontend build. For a separate development API, run `python -m uvicorn deploy.server.app:app --host 0.0.0.0 --port 8000` from the repository root. Use either that API or the standalone runner on port 8000 at a time.

## Models and saved results

Seven selected `best.pt` checkpoints are tracked under `results/runs/`: six gesture models and one Clemson meal model. Their sizes and checksums are recorded in [results/final_model_checkpoints.json](results/final_model_checkpoints.json). Other run folders may contain only configuration and results.

### KU Leuven gesture models

The table reports **event F1** from the saved development test results, not Apple Watch accuracy.

| Model | Run | Bite F1 | Sip F1 | Look-ahead |
|---|---|---:|---:|---:|
| CNN-GRU | `fd1_cnn_gru_cw_none` | 0.817 | 0.834 | 15 s |
| Dilated CNN | `fd1_cnn_cw_none` | 0.776 | 0.837 | 7.875 s |
| Causal CNN | `fd1_cnn_causal_cw_none` | 0.751 | 0.787 | 0 s |
| Causal CNN, 90Â° augmentation | `fd1_cnn_causal_la1_rot90` | 0.773 | 0.772 | 1 s |
| Causal CNN, 180Â° augmentation | `fd1_cnn_causal_la1_rot180` | 0.695 | 0.736 | 1 s |
| Transformer | `fd1_transformer_cw_none` | 0.623 | 0.654 | 15 s |

Look-ahead is future sensor context. Display delay also includes batching, processing and event finalization. The API currently defaults to `fd1_cnn_causal_la1_rot180`; rot90 can be selected when its checkpoint is deployed.

The CNN-GRU's bite-count MAE is 22.0 per test participant; eating-speed MAE is 0.86 bites/minute. These development-test results cover three participants, so they should not be treated as a broad estimate for new watch users.

### Rotation experiments

Training augmentation applies the same random 3D rotation to accelerometer and gyroscope channels before normalization. Validation/test inputs remain unchanged for ordinary scoring. The separate stress experiment deliberately rotates validation recordings to compare sensitivity to orientation.

Selected validation **bite event F1** values from [rotation_stress_validation.json](results/rotation_stress_validation.json):

| Run | 0Â° | 45Â° | 90Â° | 180Â° |
|---|---:|---:|---:|---:|
| `fd1_cnn_causal_cw_none` | 0.734 | 0.300 | 0.009 | 0.034 |
| `fd1_cnn_causal_la1_rot90` | 0.764 | 0.722 | 0.644 | 0.148 |
| `fd1_cnn_causal_la1_rot180` | 0.714 | 0.687 | 0.642 | 0.595 |

The stress experiment supports an orientation-sensitivity finding; it does not establish the cause of missed bites in a particular watch trial. Noise/gain augmentation has been drafted separately but is not integrated into the training pipeline in this checkout.

### Clemson meal model

`clemson_cnn_pw_none` has saved test episode F1 **0.694**, detects **118/165** logged episodes, and produces **1.94 false alarms per 24 hours** of recorded data. Mean start/end errors are **4.1/6.5 minutes**. Short events are harder: 45.5% of events under five minutes were found, compared with 85.7% of events lasting at least 30 minutes.

Predicted daily meal-count MAE is 1.02 and eating-time MAE is 25.9 minutes. Subgroup results with few examples, including the left-handed group with 12 eating events, remain exploratory.

### Efficiency and personalization

The saved quantization experiments reduce CNN checkpoints from about 0.87 MB to 0.27 MB. For rot90, test bite F1 is 0.773 in float32 and 0.769 in int8. CPU timings were measured on the experiment machine; the models run on the laptop/server, and watch-chip performance has not been measured.

Seven-fold personalization outputs cover all 34 KU Leuven participants and compare 0, 1, 2 and 5 minutes of labelled adaptation data. The saved base average bite F1 is 0.791, while head-only five-minute adaptation averages 0.708. **These Q5 results remain provisional:** `personalize_fd1.py` loads the development normalization once, rather than calculating it from each fold's training users. Correct that preprocessing and rerun before treating the cross-user comparison as final.

See [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md) and [results_analysis.ipynb](results_analysis.ipynb) for the original experiment summaries and figures. Some older narrative in those files predates the watch integration and latest rotation runs; the individual run files are the source for the numbers above.

## Current status and remaining work

| Area | Current status | Next step |
|---|---|---|
| Data pipeline | Acquisition, label validation, preprocessing and development splits are implemented; saved audits are available | Retain documented timestamp/identity limitations |
| Gesture and meal research | Dataset training, comparisons and evaluation outputs are saved | Keep validation/model-selection decisions distinct from test reporting |
| Personalization | Seven-fold outputs exist; fold normalization needs correction | Correct and rerun Q5 |
| Watch integration | Live Wrist Motion input and CSV/ZIP/JSONL replay are implemented | Compare rot90 and rot180 on the same labelled watch recordings |
| Real watch trials | Sips were detected in initial trials; bites were inconsistent | Evaluate utensils, hands, resting periods and false positives systematically |
| Meal demo | Model loading and generated-stream API checks pass | Validate with a labelled Clemson replay before making a live accuracy claim |
| Dashboards | Separate local/hosted flows, light/dark mode, original three charts and connection instructions | Review the local design before committing or deploying it |
| Software checks | 33 Python regressions, the hosted-UI browser checks and the local setup browser flow passed during integration review | Recheck relevant paths after functional changes; these checks do not measure recognition accuracy |
| Poster and presentation | Results and figures exist | Agree on the poster direction/content, then build it |

Optional Q8 (inferring which hand is eating from both wrists together) is not implemented.

## Research code and evaluation

| Location | Purpose |
|---|---|
| `scripts/data/` | Dataset discovery/download, validation, preprocessing and normalization |
| `scripts/train/models.py` | Gesture CNN, CNN-GRU, Transformer and Clemson EpisodeCNN |
| `scripts/train/train_fd1.py` | Gesture training; supports causal models, short look-ahead, rotation augmentation and class weights |
| `scripts/train/train_clemson.py` | Meal-window training and episode reconstruction |
| `scripts/train/personalize_fd1.py` | Seven-fold adaptation experiment; normalization correction pending |
| `scripts/train/quantize_fd1.py` | Quantization, size and CPU measurements |
| `scripts/train/analyze_clemson_meals.py` | Meal failure breakdowns and daily totals |
| `scripts/live/` | Unit/axis conversion, watch/phone parsing, replay, fixed-model runner and standalone dashboard setup |
| `deploy/server/` | FastAPI session, push, replay and stop endpoints |
| `web/` | Hosted frontend with Firebase sign-in and session history |
| `results/runs/`, `results/data_audit/`, `results/figures/` | Saved configurations, metrics, audits and figures |

Train on the prepared datasets using a **new run name**, for example:

```powershell
python scripts/train/train_fd1.py --model cnn --causal --lookahead-seconds 1 --rotate-degrees 90 --class-weight none --lr 5e-4 --dropout 0.2 --epochs 30 --patience 7 --run-name reproduce_rot90
python scripts/train/train_clemson.py --pos-weight none --run-name reproduce_clemson
```

Use validation for model/threshold selection. Add `--eval-test` only after those decisions are fixed. Event segments are reconstructed from per-sample gesture predictions using the saved minimum duration and merge gap; the dashboard displays the resulting counts rather than applying a separate bite threshold. Clemson uses window scores and start/end thresholds for episode reconstruction.

### Software checks

```powershell
python -m unittest discover -s tests -v
```

The suite checks watch/phone parsing, units, replay, session finalization and repeated stops, including the available gesture checkpoints. Generated inputs establish software behavior; they do not establish recognition accuracy. See [tests/README.md](tests/README.md).

## Limitations and data handling

- KU Leuven and Clemson have different labels and are evaluated independently; the combined dashboard has no joint accuracy result.
- Controlled Apple Watch accuracy has not been established. Sensor placement, movement style and unfamiliar users can affect transfer from dataset recordings.
- Source/target axis correspondence and target unit assumptions still need independent validation; `config/live_profiles.json` retains `verified: false` for the model targets.
- The stream converter can repeat prior values across timestamp gaps. Long gaps should be identified when evaluating a recording.
- The current personalization normalization does not isolate each fold's training users.
- Keep raw/generated datasets, personal live recordings and credentials outside Git. Preserve raw files; record transformations in code. Obtain consent for recordings and use anonymized aggregate demographics for analysis.
- This is a course research prototype. It does not provide clinical or nutritional advice.

## Data preparation reference

The detailed acquisition, validation and preprocessing instructions are retained below. The demo can use the tracked checkpoints without downloading the research datasets.

<details>
<summary>Download, validate and preprocess KU Leuven and Clemson</summary>

### Dataset 1 â€” KU Leuven FD-I

#### Purpose

KU Leuven FD-I is used for:

- eating-gesture detection,
- bite counting,
- eating vs drinking discrimination,
- unseen-user evaluation,
- few-shot personalization,
- architecture comparison,
- efficiency experiments.

The dataset contains wrist IMU recordings from both hands.

---

#### List available files

```powershell
python scripts\data\download_data.py --dataset kuleuven --list
```

Expected published files include:

```text
00_ReadMe.txt
FD-I.zip
FD-II.zip
FD1_7_fold_id_list.zip
MO.zip
```

For this project, the main required files are:

```text
FD-I.zip
FD1_7_fold_id_list.zip
00_ReadMe.txt
```

---

#### Download the README

```powershell
python scripts\data\download_data.py --dataset kuleuven --file 00_ReadMe.txt
```

---

#### Download FD-I

```powershell
python scripts\data\download_data.py --dataset kuleuven --file FD-I.zip
```

The downloader verifies the official MD5 checksum after download.

---

#### Download the published participant folds

```powershell
python scripts\data\download_data.py --dataset kuleuven --file FD1_7_fold_id_list.zip
```

The official folds are used for participant-independent evaluation.

---

#### Current validated KU Leuven results

The released FD-I label files have been validated against the dataset documentation.

Verified:

```text
Participants:       34
Total duration:     251.70 hours
Eating gestures:   4568
Drinking gestures: 1100
Sampling rate:      64 Hz
Labels:
    0 = other
    1 = eating
    2 = drinking
```

The left- and right-hand label arrays have matching participant lengths.

No unexpected label values were found.

---

#### Validate FD-I labels

After the label files are available under:

```text
data/raw/kuleuven/FD-I/
```

run:

```powershell
python scripts\data\inspect_fd1_labels.py
```

The script generates:

```text
results/data_audit/fd1_summary.json
results/data_audit/fd1_participants.csv
```

These outputs confirm:

- participant count,
- recording duration,
- eating gesture count,
- drinking gesture count,
- left/right alignment,
- unexpected labels.

---

#### Preprocess FD-I sensor data

```powershell
python scripts\data\create_fd1_dev_split.py
python scripts\data\preprocess_fd1.py
python scripts\data\validate_fd1_processed.py
python scripts\data\compute_fd1_normalization.py
```

`preprocess_fd1.py` extracts the `X_*.pkl` / `Y_*.pkl` files from `FD-I.zip` if they are not already extracted.

What the pipeline does:

```text
Split:          by participant, seed 42 â†’ 24 train / 7 validation / 3 test
Wrists:         left and right kept as separate files (6 channels each, never merged)
Sample rate:    64 Hz â†’ 16 Hz (scipy resample_poly; labels take every 4th point)
Windows:        60 s, 30 s stride (50% overlap) â†’ 960 Ã— 6 per window
Normalization:  per-channel mean/std from training participants only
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

Each `.npz` holds the full recording (`X`: float32 `[samples, 6]`, `y`: uint8 `[samples]`). `windows.csv` indexes the windows by start/end sample, so windows are not stored twice.

Validated:

```text
Participant/wrist files:  68 (34 Ã— 2)
Windows:                  60,310 (train 42,788 / validation 12,100 / test 5,422)
Label share:              ~98.8% other, ~0.8â€“0.9% eating, ~0.3â€“0.35% drinking
NaN/Inf values:           none
```

The class imbalance is left as-is in the data and will be handled during training.

The 7 official FD-I folds (`FD1_7_fold_id_list.zip`) are stored in `config/fd1_folds.json` for Q5 cross-personalization. The separate development split above is used for architecture tuning and final held-out testing.

---

#### KU Leuven limitation

FD-I contains gesture-level eating and drinking labels but does not release an independent meal start/end annotation file.

Therefore, KU Leuven is not used as the main source for eating-episode boundary evaluation.

That task is handled with Clemson All-day.

---

### Dataset 2 â€” Clemson All-day

#### Purpose

Clemson All-day is used for:

- full-day eating-episode detection,
- meal/snack interval prediction,
- false-positive evaluation in everyday activity.

The transformed data contain six wrist-motion channels at 15 Hz.

---

#### List required Clemson files

```powershell
python scripts\data\download_data.py --dataset clemson_allday --list
```

Expected output:

```text
ground_truth
transformed
demographics
```

These aliases correspond to:

```text
ground_truth â†’ EVENTfiles.zip
transformed  â†’ SHMfiles.zip
demographics â†’ ShimmerDemographics.xlsx
```

---

#### Download ground truth

```powershell
python scripts\data\download_data.py --dataset clemson_allday --file ground_truth
```

This downloads:

```text
data/raw/clemson_allday/EVENTfiles.zip
```

---

#### Download demographics

```powershell
python scripts\data\download_data.py --dataset clemson_allday --file demographics
```

This downloads:

```text
data/raw/clemson_allday/ShimmerDemographics.xlsx
```

---

#### Download transformed sensor data

```powershell
python scripts\data\download_data.py --dataset clemson_allday --file transformed
```

This downloads approximately:

```text
4.56 GB
```

to:

```text
data/raw/clemson_allday/SHMfiles.zip
```

The Clemson downloader records a SHA-256 checksum in the metadata manifest.

---

### Clemson Ground-Truth Validation

The public ground-truth archive has already been validated.

Verified:

```text
Recording files:       354
Eating-event rows:     1133
Eating-event duration: 265.24 hours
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

This means:

```text
2015-10-30 00:12:41
```

The preprocessing code handles this automatically.

Raw source files are never modified.

---

### Inspect Clemson Ground Truth

To inspect the structure of the released event archive:

```powershell
python scripts\data\inspect_clemson_allday.py
```

This checks:

- file count,
- participant/recording IDs,
- event-file structure,
- demographics structure,
- basic metadata consistency.

---

### Marker Audit

A marker-specific inspection script is also available:

```powershell
python scripts\data\inspect_clemson_event_markers.py
```

This was used to verify inconsistent whitespace in Clemson `START` and `END` lines.

It is mainly a validation/debugging utility.

---

### Preprocess Clemson Events

Run:

```powershell
python scripts\data\preprocess_clemson_events.py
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
sample_index = round(time_offset_seconds Ã— 15)
```

This mapping has been checked against the transformed sensor files (see below).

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
python scripts\data\inspect_clemson_sensors.py
python scripts\data\validate_clemson_alignment.py
```

`inspect_clemson_sensors.py` checks the `.shm` file layout. `validate_clemson_alignment.py` matches every eating event to its sensor recording.

Verified:

```text
Sensor files:        354 (one per recording, no missing or extra IDs)
Layout:              little-endian float32, 6 channels per sample, 15 Hz
Channels:            linear_acc_x, linear_acc_y, linear_acc_z, gyro_yaw, gyro_pitch, gyro_roll
Total sensor time:   4,704 hours
Events inside data:  1,132 of 1,133
```

Known issues, kept in the audit outputs rather than hidden:

- `P2055` event 2 (Lunch) ends 0.27 s after the sensor data ends. Preprocessing clips it to the sensor length.
- In 117 recordings the sensor data is shorter than the START/END log. The median difference is 0.2 s.
- In a few recordings the log is about a day longer than the sensor data. For example, `P2154` differs by 86,400.7 s and `P2118` by 94,739 s. This looks like a date error in the log. All events in these recordings still fall inside the sensor data. These differences remain documented in the alignment audits; the source logs are preserved.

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
python scripts\data\create_clemson_dev_split.py
python scripts\data\preprocess_clemson.py
python scripts\data\validate_clemson_processed.py
python scripts\data\compute_clemson_normalization.py
```

`create_clemson_dev_split.py` only needs the tracked `clemson_recording_alignment.csv`. Its output, `config/clemson_dev_split.json`, is already committed.

The other three scripts need `SHMfiles.zip` and `events.csv`.

What the pipeline does:

```text
Split:          by recording ID, seed 42 â†’ 248 train / 53 validation / 53 test (70/15/15)
Sample rate:    15 Hz, not resampled
Labels:         per sample, 1 = inside a logged eating event, 0 = otherwise
                (overlapping events are merged; events are clipped to the sensor length)
Windows:        6 min (5,400 samples), 3 min stride (50% overlap)
Normalization:  per-channel mean/std from training recordings only
```

Each Clemson recording ID has one recording, and the demographics workbook has no other participant key. The split therefore assumes one recording ID per person. If the same person was recorded under two IDs, that person could appear in more than one split.

Recordings shorter than 6 minutes produce no windows. They are listed in the preprocessing summary.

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

- the file count and split folders,
- shapes and dtypes,
- the sample count against the alignment audit,
- for NaN/Inf values,
- that the labels match `events.csv`,
- window length, stride and per-recording window count,
- the eating counts in `windows.csv`.

The full processed output is about 6 GB.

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

- recording official URLs,
- confirming dataset versions,
- recording published checksums,
- recording locally generated SHA-256 hashes,
- verifying reproducibility across group members.

---

### Validation Outputs

Lightweight validation results are stored under:

```text
results/data_audit/
```

Examples:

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

A teammate starting from scratch should follow this order.

#### Step 1 â€” Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

#### Step 2 â€” Inspect dataset sources

```powershell
python scripts\data\download_data.py --dataset kuleuven --list
python scripts\data\download_data.py --dataset clemson_allday --list
```

#### Step 3 â€” Download KU Leuven files

```powershell
python scripts\data\download_data.py --dataset kuleuven --file 00_ReadMe.txt

python scripts\data\download_data.py --dataset kuleuven --file FD-I.zip

python scripts\data\download_data.py --dataset kuleuven --file FD1_7_fold_id_list.zip
```

#### Step 4 â€” Download Clemson files

```powershell
python scripts\data\download_data.py --dataset clemson_allday --file ground_truth

python scripts\data\download_data.py --dataset clemson_allday --file demographics

python scripts\data\download_data.py --dataset clemson_allday --file transformed
```

#### Step 5 â€” Validate Clemson labels

```powershell
python scripts\data\inspect_clemson_allday.py
python scripts\data\preprocess_clemson_events.py
```

#### Step 6 â€” Validate Clemson sensors and alignment

```powershell
python scripts\data\inspect_clemson_sensors.py
python scripts\data\validate_clemson_alignment.py
```

#### Step 7 â€” Build model-ready Clemson data

```powershell
python scripts\data\create_clemson_dev_split.py
python scripts\data\preprocess_clemson.py
python scripts\data\validate_clemson_processed.py
python scripts\data\compute_clemson_normalization.py
```

#### Step 8 â€” Validate KU Leuven labels

After extracting the required FD-I label files:

```powershell
python scripts\data\inspect_fd1_labels.py
```

#### Step 9 â€” Build model-ready KU Leuven data

```powershell
python scripts\data\create_fd1_dev_split.py
python scripts\data\preprocess_fd1.py
python scripts\data\validate_fd1_processed.py
python scripts\data\compute_fd1_normalization.py
```

Both validation scripts stop with an error and list every problem they find. A clean run ends with `VALIDATION PASSED`.

---

</details>

## Course deliverables

The final package includes reproducible code, saved experiment results, figures, a poster, a demonstration/backup recording and a team presentation. Confirm submission format and timing against the current course brief. Acknowledge generative AI assistance according to the course policy.
