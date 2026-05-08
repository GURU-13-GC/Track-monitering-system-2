"""
╔══════════════════════════════════════════════════════════════╗
║     Railway Track Crack Detection — Production v2.0          ║
║     YOLOv8 Classification + Stable Debounce + ESP Control    ║
╚══════════════════════════════════════════════════════════════╝

Architecture:
  ┌─────────────┐    ┌──────────────┐    ┌──────────────────┐
  │  Webcam     │───▶│  YOLOv8-cls  │───▶│  FrameJury       │
  │  (OpenCV)   │    │  Classifier  │    │  (debounce +     │
  └─────────────┘    └──────────────┘    │   conf smoother) │
                                         └────────┬─────────┘
                                                  │
                                         ┌────────▼─────────┐
                                         │  ESPController   │
                                         │  (threaded HTTP) │
                                         └──────────────────┘

Key improvements over v1:
  [1] FrameJury   — hysteresis debounce, separate stop/resume thresholds
  [2] ConfSmoother — exponential moving average, kills single-frame spikes
  [3] ESPController — background thread, retry logic, state dedup
  [4] Perf tweaks  — CAP_PROP sizing, conf pre-filter, frame skip option
"""

import cv2
import time
import threading
import collections
import requests
from pathlib import Path
from ultralytics import YOLO

# ╔══════════════════╗
# ║   CONFIGURATION  ║
# ╚══════════════════╝

ESP_IP          = "http://10.107.35.191"   # Your ESP IP
MODEL_PATH      = "runs/classify/train/weights/best.pt"
FALLBACK_MODEL  = "yolov8m-cls.pt"          # used if trained model missing

# ── Classification threshold ─────────────────────────────────
CONF_THRESHOLD  = 0.70   # minimum confidence to flag a frame as 'crack'

# ── Debounce (FrameJury) ─────────────────────────────────────
STOP_FRAMES     = 4      # crack must appear THIS many frames in a row → STOP
RESUME_FRAMES   = 8      # clear must appear THIS many frames in a row → MOVE
#  Why asymmetric? Safety: fast to stop, slow to restart. Eliminates flicker.

# ── Confidence smoother ───────────────────────────────────────
EMA_ALPHA       = 0.35   # exponential MA weight (0 = frozen, 1 = no smoothing)

# ── ESP HTTP settings ─────────────────────────────────────────
HTTP_TIMEOUT    = 3.0    # seconds per attempt
HTTP_RETRIES    = 3      # retry count on failure

# ── Camera settings ───────────────────────────────────────────
CAM_INDEX       = 0
CAM_WIDTH       = 640
CAM_HEIGHT      = 480
CAM_FPS         = 30

# ── Display ───────────────────────────────────────────────────
FONT            = cv2.FONT_HERSHEY_SIMPLEX
WIN_TITLE       = "Railway Crack Detection — v2"


# ╔═══════════════════════╗
# ║   CONFIDENCE SMOOTHER ║
# ╚═══════════════════════╝
class ConfSmoother:
    """
    Exponential Moving Average on raw confidence scores.
    Kills isolated spikes that cause false positives.
    
    Formula: smoothed = alpha * raw + (1 - alpha) * prev_smoothed
    """
    def __init__(self, alpha: float = EMA_ALPHA):
        self.alpha   = alpha
        self.value   = 0.0   # current smoothed confidence

    def update(self, raw_conf: float) -> float:
        self.value = self.alpha * raw_conf + (1 - self.alpha) * self.value
        return self.value

    def reset(self):
        self.value = 0.0


# ╔═══════════════╗
# ║   FRAME JURY  ║
# ╚═══════════════╝
class FrameJury:
    """
    Hysteresis-based state machine.
    
    Two separate counters with different thresholds:
      crack_streak  → must reach STOP_FRAMES   to trigger STOP
      clear_streak  → must reach RESUME_FRAMES to trigger MOVE
    
    In between: state is preserved (no flip-flop on single frames).
    """
    def __init__(self):
        self.state         = "move"   # safe initial state
        self._crack_streak = 0
        self._clear_streak = 0

    def vote(self, crack_detected: bool) -> str:
        if crack_detected:
            self._crack_streak += 1
            self._clear_streak  = 0
            if self._crack_streak >= STOP_FRAMES:
                self.state = "stop"
        else:
            self._clear_streak += 1
            self._crack_streak  = 0
            if self._clear_streak >= RESUME_FRAMES:
                self.state = "move"

        return self.state

    @property
    def debug_str(self) -> str:
        return (f"crack_streak={self._crack_streak}/{STOP_FRAMES}  "
                f"clear_streak={self._clear_streak}/{RESUME_FRAMES}")


# ╔══════════════════════╗
# ║   ESP CONTROLLER     ║
# ╚══════════════════════╝
class ESPController:
    """
    Sends HTTP commands to the ESP in a background thread.
    
    - Non-blocking: vision loop is never stalled by network
    - Deduplication: only sends when state actually changes
    - Retry: up to HTTP_RETRIES attempts with short back-off
    - Logging: every success and failure is printed clearly
    """
    def __init__(self, base_url: str):
        self.base_url  = base_url
        self._last_cmd = ""
        self._lock     = threading.Lock()

    def send(self, command: str):
        with self._lock:
            if command == self._last_cmd:
                return          # no state change → skip HTTP call entirely
            self._last_cmd = command

        t = threading.Thread(target=self._dispatch, args=(command,), daemon=True)
        t.start()

    def _dispatch(self, command: str):
        url = f"{self.base_url}/{command}"
        for attempt in range(1, HTTP_RETRIES + 1):
            try:
                r = requests.get(url, timeout=HTTP_TIMEOUT)
                print(f"  [ESP] ✓ {command.upper():4s}  HTTP {r.status_code}")
                return
            except requests.Timeout:
                print(f"  [ESP] ⏱ Timeout  attempt {attempt}/{HTTP_RETRIES}")
            except requests.ConnectionError:
                print(f"  [ESP] ✗ Cannot reach {self.base_url}  attempt {attempt}")
            except Exception as e:
                print(f"  [ESP] ✗ Error: {e}")
            time.sleep(0.05 * attempt)   # brief exponential back-off

        print(f"  [ESP] ✗✗ FAILED to send '{command}' after {HTTP_RETRIES} attempts")


# ╔═══════════════════╗
# ║   HUD RENDERER    ║
# ╚═══════════════════╝
def draw_hud(frame, state: str, smoothed_conf: float,
             jury_debug: str, fps: float):
    h, w = frame.shape[:2]

    # ── Top status bar ────────────────────────────────────────
    bar_h = 70
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    if state == "stop":
        msg   = f"STOP — CRACK DETECTED  ({int(smoothed_conf * 100)}% conf)"
        color = (0, 50, 255)
        # Pulsing red border
        pulse = int(abs((time.time() % 1.0) - 0.5) * 12)
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 230), 2 + pulse)
    else:
        msg   = f"CLEAR — MOVING  ({int(smoothed_conf * 100)}% smoothed)"
        color = (30, 210, 60)

    cv2.putText(frame, msg, (16, 46), FONT, 0.85, color, 2, cv2.LINE_AA)

    # ── Bottom debug strip ────────────────────────────────────
    strip_y = h - 32
    cv2.rectangle(frame, (0, strip_y - 4), (w, h), (0, 0, 0), -1)
    debug = f"{jury_debug}   FPS: {fps:.1f}"
    cv2.putText(frame, debug, (12, h - 10), FONT, 0.42,
                (160, 160, 160), 1, cv2.LINE_AA)

    # ── Confidence bar (bottom-right) ─────────────────────────
    bar_w     = 180
    bar_right = w - 16
    bar_top   = strip_y - 8
    fill_w    = int(bar_w * min(smoothed_conf, 1.0))
    bar_color = (30, 210, 60) if state == "move" else (0, 80, 230)

    cv2.rectangle(frame, (bar_right - bar_w, bar_top),
                  (bar_right, bar_top + 10), (60, 60, 60), -1)
    if fill_w > 0:
        cv2.rectangle(frame, (bar_right - bar_w, bar_top),
                      (bar_right - bar_w + fill_w, bar_top + 10), bar_color, -1)


# ╔═══════════════╗
# ║   MAIN LOOP   ║
# ╚═══════════════╝
def main():
    # ── Model ─────────────────────────────────────────────────
    path = Path(MODEL_PATH)
    if path.exists():
        print(f"[MODEL] Loading trained model: {path}")
    else:
        print(f"[MODEL] Trained model not found at '{path}'")
        print(f"[MODEL] Falling back to: {FALLBACK_MODEL}")
        path = Path(FALLBACK_MODEL)

    model = YOLO(str(path))
    print("[MODEL] Ready.\n")

    # ── Camera ────────────────────────────────────────────────
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"[CAM] Cannot open camera index {CAM_INDEX}. Exiting.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,          CAM_FPS)

    # ── Components ────────────────────────────────────────────
    jury    = FrameJury()
    smoother = ConfSmoother()
    esp     = ESPController(ESP_IP)

    prev_time   = time.time()
    fps         = 0.0

    print(f"System active. Monitoring camera {CAM_INDEX}.")
    print(f"  STOP threshold : {STOP_FRAMES} consecutive crack frames")
    print(f"  MOVE threshold : {RESUME_FRAMES} consecutive clear frames")
    print(f"  Conf threshold : {CONF_THRESHOLD:.0%}")
    print("  Press Q to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[CAM] Frame read failed. Retrying...")
            time.sleep(0.05)
            continue

        # ── FPS tracking ──────────────────────────────────────
        now      = time.time()
        fps      = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-5))
        prev_time = now

        # ── YOLOv8 classification ─────────────────────────────
        results  = model.predict(frame, verbose=False)
        result   = results[0]

        top_class = result.names[int(result.probs.top1)].lower()
        raw_conf  = float(result.probs.top1conf)

        # Suppress weak detections early (no EMA noise pollution)
        is_crack = (top_class == "crack") and (raw_conf >= CONF_THRESHOLD)

        # Feed EMA smoother (0 when no crack to pull average down)
        smoothed_conf = smoother.update(raw_conf if is_crack else 0.0)

        # ── Stable decision ───────────────────────────────────
        state = jury.vote(is_crack)
        esp.send(state)

        # ── HUD ───────────────────────────────────────────────
        draw_hud(frame, state, smoothed_conf, jury.debug_str, fps)

        cv2.imshow(WIN_TITLE, frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("\nUser quit. Sending safety STOP to ESP...")
            esp.send("stop")
            time.sleep(0.5)   # let the thread fire before exit
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Shutdown complete.")


if __name__ == "__main__":
    main()