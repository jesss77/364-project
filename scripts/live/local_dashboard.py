"""Standalone dashboard setup; uses local inference classes, never a hosted API."""

import json
import sys
import threading
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from deploy.server.app import PROFILES, Session, available_runs
from convert import parse_axes
from run_live import local_address
from ui_server import PAGE_PATH


class SetupError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


class LocalController:
    def __init__(self, gesture_run=None, meal_run=None, sensor_source="phone",
                 profile="sensor_logger", axes="x,y,z", save_path=None):
        self.lock = threading.RLock()
        self.gesture, self.meal = available_runs()
        self.gesture_names = {item["run"] for item in self.gesture}
        self.meal_names = {item["run"] for item in self.meal}
        preferred = gesture_run or "fd1_cnn_causal_la1_rot90"
        if gesture_run and gesture_run not in self.gesture_names:
            raise SetupError(f"Gesture checkpoint not available: {gesture_run}")
        if not self.gesture:
            raise SetupError("No gesture checkpoints are available in results/runs.")
        if meal_run and meal_run not in self.meal_names:
            raise SetupError(f"Meal checkpoint not available: {meal_run}")
        if profile not in PROFILES["sources"]:
            raise SetupError(f"Unknown sensor profile: {profile}")
        parse_axes(axes)
        self.defaults = {
            "gesture_run": preferred if preferred in self.gesture_names else self.gesture[0]["run"],
            "meal_run": meal_run, "sensor_source": sensor_source,
        }
        self.profile = profile
        self.axes = axes
        self.save_path = Path(save_path).expanduser() if save_path else None
        self.save_file = None
        self.recording = None
        self.session = None
        self.push_url = ""

    def catalog(self):
        return {
            "gesture": self.gesture, "meal": self.meal,
            "sensor_sources": ["phone", "watch"] if self.profile == "sensor_logger" else ["phone"], "defaults": self.defaults,
            "push_url": self.push_url,
        }

    def _snapshot(self):
        snapshot = self.session.snapshot(full=True) if self.session else {
            "info": {"source": "Local listener", "lookahead": 0},
            "time": 0, "finished": False, "counts": {"bite": 0, "sip": 0},
            "events": [], "meal": None,
        }
        snapshot["local"] = {
            "running": bool(self.session and not self.session.finished),
            "push_url": self.push_url,
            "recording": self.recording.name if self.recording else None,
        }
        return snapshot

    def snapshot(self):
        with self.lock:
            return self._snapshot()

    def start(self, body):
        if not isinstance(body, dict):
            raise SetupError("Choose a device and model.")
        gesture, meal = body.get("gesture_run"), body.get("meal_run") or None
        source = body.get("sensor_source")
        if not isinstance(gesture, str) or gesture not in self.gesture_names:
            raise SetupError("Choose an available gesture model.")
        if meal is not None and (not isinstance(meal, str) or meal not in self.meal_names):
            raise SetupError("Choose an available meal model, or Off.")
        if source not in ("phone", "watch"):
            raise SetupError("Choose Phone or Apple Watch.")
        if source == "watch" and self.profile != "sensor_logger":
            raise SetupError("Watch input requires the sensor_logger profile.")
        with self.lock:
            if self.session and not self.session.finished:
                raise SetupError("Stop the current recording before changing device or model.", 409)
            # Construct everything before replacing the previous completed session.
            session = Session(uuid.uuid4().hex, gesture, meal, self.profile, self.axes, source)
            recording, save_file = None, None
            if self.save_path:
                suffix = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + session.id[:6]
                recording = self.save_path.with_name(self.save_path.stem + "-" + suffix + ".jsonl")
                save_file = recording.open("x", encoding="utf-8")
            self.session = session
            self.recording, self.save_file = recording, save_file
            if recording:
                print(f"Saving pushed messages to: {recording}")
            print(f"Recording: {source}, gesture {gesture}, meal {meal or 'off'}")
            return self._snapshot()

    def push(self, data):
        with self.lock:
            if self.session is None or self.session.finished:
                raise SetupError("Start a recording in the local dashboard first.", 409)
            if self.save_file is not None:
                self.save_file.write(json.dumps(data) + "\n")
                self.save_file.flush()
            self.session.push(data)

    def stop(self):
        with self.lock:
            if self.session is not None:
                self.session.finish()
            if self.save_file is not None:
                self.save_file.close()
                self.save_file = None
            return self._snapshot()


def handler_for(controller, role):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, content_type="application/json"):
            payload = json.dumps(body).encode("utf-8") if content_type == "application/json" else body
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            path = urlsplit(self.path).path
            if role == "push":
                if path not in ("/", "/push"):
                    return self.reply(404, {"detail": "Not found"})
                return self.reply(200, b"Local sensor listener is running.\n", "text/plain")
            if path in ("/", "/index.html"):
                return self.reply(200, PAGE_PATH.read_bytes(), "text/html; charset=utf-8")
            if path == "/state":
                return self.reply(200, controller.snapshot())
            if path == "/models":
                return self.reply(200, controller.catalog())
            return self.reply(404, {"detail": "Not found"})

        def do_POST(self):
            # Consume bounded request bodies before replying, including rejected
            # routes. Closing a Windows socket with unread data can reset it
            # before the client receives the HTTP error response.
            try:
                length = int(self.headers.get("Content-Length", 0))
                if length < 0 or length > 16 * 1024 * 1024:
                    return self.reply(413, {"detail": "Message is too large"})
                raw = self.rfile.read(length)
            except (ValueError, OverflowError):
                return self.reply(400, {"detail": "Invalid Content-Length"})
            path = urlsplit(self.path).path
            allowed = ("/", "/push") if role == "push" else ("/start", "/stop")
            if path not in allowed:
                return self.reply(404, {"detail": "Not found"})
            # Browser setup controls are local and JSON-only; Sensor Logger uses
            # the separate push listener. No cloud session or authentication exists.
            if role == "ui":
                origin = self.headers.get("Origin")
                expected = f"http://{self.headers.get('Host')}"
                if origin and origin != expected:
                    return self.reply(403, {"detail": "Use the local dashboard to control recording."})
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    return self.reply(415, {"detail": "Expected application/json"})
            try:
                body = json.loads(raw) if raw else {}
                if role == "push":
                    controller.push(body)
                    return self.reply(200, {"ok": True})
                result = controller.start(body) if path == "/start" else controller.stop()
                return self.reply(200, result)
            except SetupError as error:
                return self.reply(error.status, {"detail": str(error)})
            except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
                return self.reply(400, {"detail": str(error)})
            except Exception as error:
                print(f"Local dashboard error: {error}")
                return self.reply(500, {"detail": "Could not complete the request; check the terminal."})

        def log_message(self, *args):
            pass

    return Handler


class LocalDashboard:
    def __init__(self, listen_port=8000, ui_port=8050, **options):
        self.controller = LocalController(**options)
        self.threads = []
        self.ui_server = ThreadingHTTPServer(("127.0.0.1", ui_port), handler_for(self.controller, "ui"))
        try:
            self.push_server = ThreadingHTTPServer(("0.0.0.0", listen_port), handler_for(self.controller, "push"))
        except Exception:
            self.ui_server.server_close()
            raise
        self.controller.push_url = f"http://{local_address()}:{self.push_server.server_port}/"

    def start(self):
        for server in (self.ui_server, self.push_server):
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.threads.append(thread)

    def close(self):
        self.controller.stop()
        for server in (self.ui_server, self.push_server):
            if self.threads:
                server.shutdown()
            server.server_close()
        for thread in self.threads:
            thread.join(timeout=2)


def serve(args):
    dashboard = LocalDashboard(
        args.listen, args.ui, gesture_run=args.gesture_run, meal_run=args.meal_run,
        sensor_source=args.sensor_source, profile=args.profile, axes=args.axes, save_path=args.save,
    )
    dashboard.start()
    print(f"Dashboard: http://localhost:{dashboard.ui_server.server_port}/")
    print("Choose a device and models in the dashboard, then select Start recording.")
    print(f"Sensor Logger HTTP Push: {dashboard.controller.push_url}")
    try:
        while True:
            threading.Event().wait(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        dashboard.close()


if __name__ == "__main__":
    raise SystemExit("Run: python scripts/live/run_live.py --setup --listen 8000 --ui 8050")
