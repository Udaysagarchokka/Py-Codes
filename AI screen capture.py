"""
Video Human Frame Extractor — Smooth Preview Edition  (PyCharm)
===============================================================
- Video plays SMOOTHLY in real-time in the preview window
- Human detection runs silently every 0.5 seconds in the background
- Green boxes drawn when humans are detected
- "SAVED!" flashes on screen when a frame is captured
- Stops AUTOMATICALLY and CORRECTLY when video ends
- Press Q to stop early

Requirements:
    pip install opencv-python numpy ultralytics

HOW TO USE:
    1. Set VIDEO_PATH and OUTPUT_DIR below
    2. Press ▶️ Run in PyCharm
"""


import cv2
import numpy as np
import os
import time
import threading

# ══════════════════════════════════════════════
#  ★  EDIT THESE BEFORE RUNNING
# ══════════════════════════════════════════════

VIDEO_PATH = r"C:\Users\udays\All Natasha Romanoff Scenes (4K ULTRA HD) [iMWgn3eFDUQ].webm"  # ← your video file
OUTPUT_DIR = r"D:\nat"    # ← folder to save frames

USE_YOLO     = True    # True = YOLOv8 (accurate) | False = HOG (no install)
INTERVAL_SEC = 5.0     # run detection every N seconds
CONFIDENCE   = 0.45    # YOLO min confidence

PREVIEW_WIDTH  = 960
PREVIEW_HEIGHT = 540

# ─────────────────────────────────────────────


# ══════════════════════════════════════════════
# 1.  DETECTOR LOADER
# ══════════════════════════════════════════════

def load_detector(use_yolo: bool):
    if use_yolo:
        try:
            from ultralytics import YOLO
            model = YOLO("yolov8n.pt")
            print("[✓] YOLOv8 loaded")
            return ("yolo", model)
        except ImportError:
            print("[!] ultralytics not found — falling back to HOG")
            print("    Fix: pip install ultralytics")

    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    print("[✓] HOG detector loaded (built-in)")
    return ("hog", hog)


def detect_humans(frame, detector, confidence):
    kind, model = detector
    if kind == "yolo":
        results = model(frame, verbose=False, conf=confidence, classes=[0])
        boxes = [[int(x) for x in b.xyxy[0]] for b in results[0].boxes]
        return len(boxes) > 0, boxes
    else:
        h, w = frame.shape[:2]
        sc = 640 / w if w > 640 else 1.0
        small = cv2.resize(frame, (int(w * sc), int(h * sc)))
        rects, _ = model.detectMultiScale(small, winStride=(8,8), padding=(4,4), scale=1.05)
        boxes = [[int(x/sc), int(y/sc), int((x+bw)/sc), int((y+bh)/sc)]
                 for (x,y,bw,bh) in rects]
        return len(boxes) > 0, boxes


# ══════════════════════════════════════════════
# 2.  SAVE
# ══════════════════════════════════════════════

def save_frame(frame, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cv2.imwrite(path, frame, [cv2.IMWRITE_PNG_COMPRESSION, 0])
    kb = os.path.getsize(path) / 1024
    h, w = frame.shape[:2]
    print(f"  [✓] {os.path.basename(path)}  ({w}×{h}px  {kb:.0f} KB)")


# ══════════════════════════════════════════════
# 3.  OVERLAY DRAWING
# ══════════════════════════════════════════════

def draw_overlay(preview, boxes, saved, current_sec, duration_s, flash):
    h, w = preview.shape[:2]

    # bounding boxes
    for (x1, y1, x2, y2) in boxes:
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(preview, "Human", (x1, max(y1-8, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # top bar background
    overlay = preview.copy()
    cv2.rectangle(overlay, (0, 0), (w, 40), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, preview, 0.45, 0, preview)

    # progress bar
    py1, py2 = 44, 52
    cv2.rectangle(preview, (10, py1), (w-10, py2), (70, 70, 70), -1)
    fill = int(10 + (w-20) * min(current_sec / max(duration_s, 1), 1.0))
    cv2.rectangle(preview, (10, py1), (fill, py2), (0, 210, 0), -1)

    # time display — capped so it never shows > duration
    display_sec = min(current_sec, duration_s)
    elapsed = f"{int(display_sec//60):02d}:{display_sec%60:04.1f}"
    total   = f"{int(duration_s//60):02d}:{duration_s%60:04.1f}"
    cv2.putText(preview, f"{elapsed} / {total}", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)

    # saved counter
    label = f"Saved: {saved}"
    (lw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.putText(preview, label, (w - lw - 12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 230, 255), 2)

    # SAVED flash
    if flash:
        msg = "SAVED!"
        (mw, mh), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_DUPLEX, 1.8, 3)
        mx, my = (w-mw)//2, (h+mh)//2
        cv2.putText(preview, msg, (mx+2, my+2),
                    cv2.FONT_HERSHEY_DUPLEX, 1.8, (0, 0, 0), 5)
        cv2.putText(preview, msg, (mx, my),
                    cv2.FONT_HERSHEY_DUPLEX, 1.8, (0, 255, 120), 3)

    cv2.putText(preview, "Q = quit", (12, h-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1)

    return preview


# ══════════════════════════════════════════════
# 4.  SHARED STATE  (between main thread & detection thread)
# ══════════════════════════════════════════════

class State:
    def __init__(self):
        self.lock        = threading.Lock()
        self.boxes       = []        # latest detection boxes
        self.saved       = 0
        self.flash       = False
        self.flash_until = 0.0
        self.stop        = False     # signals threads to exit


# ══════════════════════════════════════════════
# 5.  DETECTION THREAD  (runs every INTERVAL_SEC on a copy of current frame)
# ══════════════════════════════════════════════

def detection_worker(state: State, detector, video_name: str,
                     fps: float, frame_holder: dict):
    """
    Runs in a background thread.
    Wakes every INTERVAL_SEC, grabs the latest frame, detects, saves if needed.
    """
    next_run = time.time()

    while True:
        now = time.time()

        with state.lock:
            if state.stop:
                break

        # sleep until next detection interval
        sleep_for = next_run - now
        if sleep_for > 0:
            time.sleep(sleep_for)
        next_run = time.time() + INTERVAL_SEC

        # grab a thread-safe copy of the current frame + its timestamp
        with state.lock:
            if frame_holder.get("frame") is None:
                continue
            frame_copy = frame_holder["frame"].copy()
            frame_sec  = frame_holder["sec"]
            if state.stop:
                break

        found, boxes = detect_humans(frame_copy, detector, CONFIDENCE)

        with state.lock:
            state.boxes = boxes

        if found:
            ts       = f"{frame_sec:.1f}".replace(".", "_")
            out_path = os.path.join(OUTPUT_DIR, f"{video_name}_t{ts}s.png")
            save_frame(frame_copy, out_path)
            with state.lock:
                state.saved      += 1
                state.flash       = True
                state.flash_until = time.time() + 1.0


# ══════════════════════════════════════════════
# 6.  MAIN — smooth playback loop
# ══════════════════════════════════════════════

def main():
    if not os.path.exists(VIDEO_PATH):
        print(f"\n[✗] Video not found: {VIDEO_PATH}")
        print("    → Update VIDEO_PATH at the top of this script.")
        return

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"[✗] Cannot open video: {VIDEO_PATH}")
        return

    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s   = total_frames / fps          # TRUE duration — never exceeded
    frame_delay  = 1.0 / fps                   # seconds per frame for real-time play
    video_name   = os.path.splitext(os.path.basename(VIDEO_PATH))[0]

    print("=" * 60)
    print("  Human Frame Extractor  — Smooth Preview")
    print("=" * 60)
    print(f"  Video    : {os.path.basename(VIDEO_PATH)}")
    print(f"  Duration : {duration_s:.1f}s  |  FPS: {fps:.1f}")
    print(f"  Interval : detect every {INTERVAL_SEC}s")
    print(f"  Detector : {'YOLOv8' if USE_YOLO else 'HOG (built-in)'}")
    print(f"  Output   : {OUTPUT_DIR}")
    print(f"  Press Q in the preview window to stop early.")
    print("=" * 60)

    detector     = load_detector(USE_YOLO)
    state        = State()
    frame_holder = {"frame": None, "sec": 0.0}   # shared between threads

    # start detection background thread
    det_thread = threading.Thread(
        target=detection_worker,
        args=(state, detector, video_name, fps, frame_holder),
        daemon=True,
    )
    det_thread.start()

    cv2.namedWindow("Human Frame Extractor", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Human Frame Extractor", PREVIEW_WIDTH, PREVIEW_HEIGHT)

    frame_count  = 0
    play_start   = time.time()     # wall clock when playback began

    while True:
        ret, frame = cap.read()

        # ── VIDEO ENDED — correct stop ────────
        if not ret or frame is None:
            print("\n[✓] Video finished.")
            break

        frame_count += 1
        current_sec  = min(frame_count / fps, duration_s)   # NEVER exceed duration

        # push frame to detection thread
        with state.lock:
            frame_holder["frame"] = frame
            frame_holder["sec"]   = current_sec

        # ── build preview ─────────────────────
        preview = cv2.resize(frame, (PREVIEW_WIDTH, PREVIEW_HEIGHT))

        # scale boxes to preview size
        oh, ow = frame.shape[:2]
        sx, sy = PREVIEW_WIDTH / ow, PREVIEW_HEIGHT / oh
        with state.lock:
            scaled_boxes = [[int(x1*sx), int(y1*sy), int(x2*sx), int(y2*sy)]
                            for x1,y1,x2,y2 in state.boxes]
            saved  = state.saved
            flash  = state.flash and time.time() < state.flash_until
            if not flash:
                state.flash = False

        preview = draw_overlay(preview, scaled_boxes, saved,
                               current_sec, duration_s, flash)
        cv2.imshow("Human Frame Extractor", preview)

        # ── real-time pacing ──────────────────
        # sleep just enough so video plays at correct speed
        elapsed     = time.time() - play_start
        expected    = frame_count * frame_delay
        spare       = expected - elapsed
        wait_ms     = max(1, int(spare * 1000))

        key = cv2.waitKey(wait_ms) & 0xFF
        if key == ord('q'):
            print("\n[!] Stopped early by user (Q pressed).")
            break

    # ── shutdown ──────────────────────────────
    with state.lock:

        state.stop = True

    cap.release()
    cv2.destroyAllWindows()
    det_thread.join(timeout=3)

    with state.lock:
        final_saved = state.saved

    print(f"\n{'=' * 60}")
    print(f"  Done!  Saved {final_saved} frame(s) to: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()