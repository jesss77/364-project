# Live Demo, Web Server & Sensor Logger Guide

This guide covers everything needed to run the eating-behavior live demo locally or via the full web interface (FastAPI backend + Firebase Auth/Firestore frontend) and connect **Sensor Logger** from a smartphone or Apple Watch.

> **All 9 selected model checkpoints (`best.pt`) are already tracked in Git** under `results/runs/` — you do **not** need to download raw datasets or retrain models to run the live demo.

---

## 1. Prerequisites & Installation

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

If you also want to run the **Full Web App (`web/`) with Firebase Sign-In & History** (Option B below), you will also need **Node.js 18+** (to build `web/firebase-key.js` from your `FIREBASE_API_KEY`).

---

## 2. Option A — Quickest Local Demo (No API Key / No Firebase Needed)

This mode serves both the local dashboard UI and the Sensor Logger HTTP listener directly from Python.

### Interactive Setup Mode (Recommended)
```bash
python scripts/live/run_live.py --setup --listen 8000 --ui 8050 --save session.jsonl
```
1. Open **`http://localhost:8050/`** in your browser.
2. In the dashboard, choose your **Device** (`Phone` or `Apple Watch`), **Gesture Model** (provisional right-hand demo: `fd1_cnn_causal_la1_rot90_noise`, axes `x,y,z`; see [watch findings](WATCH_VALIDATION.md)), and optional **Meal Model** (`clemson_cnn_pw_none`).
3. Click **Start recording** and connect Sensor Logger (see [Section 4](#4-connect-sensor-logger-phone-or-apple-watch)).

### Fixed CLI Mode or Offline Replay
- **Replay a recorded Sensor Logger `.zip`, folder, `.jsonl`, or CSV file at real-time speed (`--speed 1`):**
  ```bash
  python scripts/live/run_live.py --gesture-run fd1_cnn_causal_la1_rot90 --meal-run clemson_cnn_pw_none --replay recording.zip --speed 1 --ui 8050
  ```
- **Replay an Apple Watch Wrist Motion export:**
  ```bash
  python scripts/live/run_live.py --gesture-run fd1_cnn_causal_la1_rot90 --sensor-source watch --replay watch_export.zip --speed 1 --ui 8050
  ```

---

## 3. Option B — Full Web App (FastAPI Backend + Firebase Frontend)

Use this mode for the full web interface (`web/`) with Google Sign-In, QR-code pairing, and Firestore saved session history.

| Component | Live Hosted URL |
|---|---|
| Hosted Dashboard (Vercel) | [bite-monitor.vercel.app](https://bite-monitor.vercel.app/) |
| Backend API (Render) | [bite-monitor-api.onrender.com](https://bite-monitor-api.onrender.com/) |

### Using the Already-Hosted App
1. Open [bite-monitor.vercel.app](https://bite-monitor.vercel.app/) and sign in with Google.
2. Select **Phone** or **Apple Watch**, pick a gesture model (and optional meal model), and click **Start listening**.
3. Copy the session-specific HTTP Push URL (or scan the QR code) into Sensor Logger and tap **Start Recording** (see [Section 4](#4-connect-sensor-logger-phone-or-apple-watch)).
4. Click **Stop and save** when finished — the summary is saved to your Firestore **History** tab.

### Running the Full Web App & API Locally

#### Step 3.1 — Configure Environment Variables & Firebase API Key
1. Copy `.env.example` to `web/.env` (both `.env` files and `web/firebase-key.js` are gitignored so keys are never committed):
   ```powershell
   copy .env.example web\.env
   ```
   *(macOS/Linux: `cp .env.example web/.env`)*
2. Open `web/.env` and fill in your **`FIREBASE_API_KEY`** from **Firebase Console → Project Settings → Your Apps → Web app → `apiKey`**.
   - If using your **own** Firebase project instead of the team's `bite-monitor` project, also update `authDomain`, `projectId`, `storageBucket`, `messagingSenderId`, and `appId` in [`web/config.js`](web/config.js), enable **Google Sign-In** in Firebase Authentication, deploy [`deploy/firebase/firestore.rules`](deploy/firebase/firestore.rules), and add `localhost` (and your Vercel domain) under **Authentication → Settings → Authorized domains**.
3. Generate `web/firebase-key.js` using Node.js (from the repository root):
   ```powershell
   node --env-file=web/.env web/build-config.cjs
   ```
   *(Or set `$env:FIREBASE_API_KEY="..."` / `export FIREBASE_API_KEY="..."` and run `node web/build-config.cjs`. On Vercel, set `FIREBASE_API_KEY` in Project Settings → Environment Variables with `web/` as project root; `web/vercel.json` runs `node build-config.cjs` automatically.)*

#### Step 3.2 — Start the FastAPI Model Server
Run the inference backend locally on port `8000` *(only one service should use port `8000` at a time — stop `run_live.py` first if running)*:
```bash
python -m uvicorn deploy.server.app:app --host 0.0.0.0 --port 8000
```
- Verify it is running by opening **`http://localhost:8000/models`** (should return JSON listing the available gesture and meal checkpoints).
- **Or run with Docker** (same container used on Render):
  ```bash
  docker build -f deploy/server/Dockerfile -t bite-monitor-api .
  docker run -p 10000:10000 bite-monitor-api
  ```

#### Step 3.3 — Start the Web Interface (`web/`)
In a second terminal, serve the static frontend:
```bash
python -m http.server 3000 -d web
```
1. Open **`http://localhost:3000/`** in your browser and sign in with Google.
2. In the **API URL** box:
   - Use **`http://localhost:8000`** (or **`http://<LAPTOP_IP>:8000`** so the generated QR code points your phone at your laptop's local IP!).
   - Or leave the default hosted Render API (`https://bite-monitor-api.onrender.com`).
3. Choose **Phone** or **Apple Watch**, pick a gesture model (`fd1_cnn_causal_la1_rot90` or `fd1_cnn_causal_la1_rot180`), click **Start session**, and scan the QR code or copy the Push URL into Sensor Logger.

---

## 4. Connect Sensor Logger (Phone or Apple Watch)

### Step 4.1 — Same Wi-Fi Network (Local Server Only)
- If pushing to your **laptop**, connect the phone and laptop to the **same Wi-Fi network** (home Wi-Fi or your phone's mobile hotspot — campus Wi-Fi often blocks local ports).
- If pushing to the **hosted Render API**, any Wi-Fi or cellular connection works.

### Step 4.2 — Find Your Laptop's IP Address (Local Server Only)
`run_live.py` prints the exact Push URL automatically on startup. To check manually:
- **Windows:** run `ipconfig` → **Wireless LAN adapter Wi-Fi** → **`IPv4 Address`** (e.g., `192.168.1.25`).
- **macOS:** run `ipconfig getifaddr en0` (or **System Settings → Wi-Fi → Details**).

Your local Push URL is `http://<LAPTOP_IP>:8000/` (for `run_live.py`) or `http://<LAPTOP_IP>:8000/sessions/<SESSION_ID>/push` (for FastAPI / shown in the QR code).

### Step 4.3 — Required Sensor Logger Settings
1. **Settings → Standardise Units & Frames:** turn **ON** *(mandatory — ensures `m/s²` and `rad/s` match `config/live_profiles.json`!)*.
2. **Sensors to enable:**
   - **Phone mode:** `Accelerometer`, `Gyroscope`, and `Gravity`
   - **Apple Watch mode:** `Wrist Motion`
3. **HTTP Push:**
   - Turn **HTTP Push** **ON**.
   - Paste the Push URL (or scan the QR code in the web interface).
   - Tap **Test Push** to verify connectivity, then tap **Start Recording**.

---

## 5. Axis Calibration & Troubleshooting

- **Axis checks:** Keep the tested watch mounting and `--axes x,y,z` for the provisional demo. The existing `find_axes.py` helper reads phone input by default and has no watch-source option, so do not use it directly on Wrist Motion JSONL. Candidate mappings need physical verification and a separate validation recording; matching total counts is insufficient. See [orientation findings](WATCH_VALIDATION.md#orientation-investigation).
- **Detection timing:** Gesture timing depends on look-ahead, batching, inference steps and event closure. The Clemson model (`clemson_cnn_pw_none`) needs **six minutes of recorded history** for its first estimate and updates every three minutes. The meal need not last six minutes, and the model does not necessarily declare eating at the first update. The [Clemson explanation](WATCH_VALIDATION.md#clemson-separate-validation-status) covers the research rationale and remaining watch test.
- **Phone cannot reach laptop:** Allow Python through Windows Defender Firewall (Private networks), or connect the laptop to the **phone's mobile hotspot** and update the IP.
- **Verify all demo & server tests:**
  ```bash
  python -m unittest discover -s tests -v
  ```
