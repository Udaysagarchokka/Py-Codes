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
    1. Set the paths and mode flags below
    2. Press ▶ Run in PyCharm
"""

import cv2
import numpy as np
import os
import time
import threading

# ══════════════════════════════════════════════
#  ★  EDIT THESE BEFORE RUNNING
# ══════════════════════════════════════════════

# ── Mode ──────────────────────────────────────
PROCESS_ALL = True     # False = single video | True = all videos in folder

# ── Single-video mode (used when PROCESS_ALL = False) ─────────────────────
VIDEO_PATH   = r"C:\Users\udays\Videos\NVIDIA\Video-193.mp4"   # ← path to your video file

# ── Folder mode (used when PROCESS_ALL = True) ────────────────────────────
VIDEO_FOLDER = r"C:\Users\udays\Videos\NVIDIA"             # ← folder containing your videos
VIDEO_EXTS   = (".mp4", ".mov", ".avi", ".mkv", ".wmv", ".flv", ".webm")

# ── Shared output folder (frames always saved here) ───────────────────────
OUTPUT_DIR   = r"C:\Users\udays\Videos\NVIDIA\output"

# ── Detector & playback settings ──────────────────────────────────────────
USE_YOLO       = True    # True = YOLOv8 (accurate) | False = HOG (no install)
INTERVAL_SEC   = 0.3     # run detection every N seconds
CONFIDENCE     = 0.45    # YOLO min confidence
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
        rects, _ = model.detectMultiScale(small, winStride=(8, 8), padding=(4, 4), scale=1.05)
        boxes = [[int(x/sc), int(y/sc), int((x+bw)/sc), int((y+bh)/sc)]
                 for (x, y, bw, bh) in rects]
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

def draw_overlay(preview, boxes, saved, current_sec, duration_s, flash,
                 video_index=None, video_total=None, video_label=None):
    h, w = preview.shape[:2]

    # bounding boxes
    for (x1, y1, x2, y2) in boxes:
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(preview, "Human", (x1, max(y1-8, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # top bar background — taller in folder mode to fit the file name row
    bar_h = 60 if video_index is not None else 40
    overlay = preview.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, preview, 0.45, 0, preview)

    # progress bar
    py1, py2 = bar_h + 4, bar_h + 12
    cv2.rectangle(preview, (10, py1), (w-10, py2), (70, 70, 70), -1)
    fill = int(10 + (w-20) * min(current_sec / max(duration_s, 1), 1.0))
    cv2.rectangle(preview, (10, py1), (fill, py2), (0, 210, 0), -1)

    # time display
    display_sec = min(current_sec, duration_s)
    elapsed = f"{int(display_sec//60):02d}:{display_sec%60:04.1f}"
    total   = f"{int(duration_s//60):02d}:{duration_s%60:04.1f}"
    cv2.putText(preview, f"{elapsed} / {total}", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)

    # saved counter (top-right of first row)
    label = f"Saved: {saved}"
    (lw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.putText(preview, label, (w - lw - 12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 230, 255), 2)

    # folder-mode: video index + file name on second row
    if video_index is not None and video_total is not None and video_label:
        folder_info = f"[{video_index}/{video_total}]  {video_label}"
        cv2.putText(preview, folder_info, (12, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 50), 1)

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
# 4.  SHARED STATE
# ══════════════════════════════════════════════

class State:
    def __init__(self):
        self.lock        = threading.Lock()
        self.boxes       = []
        self.saved       = 0
        self.flash       = False
        self.flash_until = 0.0
        self.stop        = False


# ══════════════════════════════════════════════
# 5.  DETECTION THREAD
# ══════════════════════════════════════════════

def detection_worker(state: State, detector, video_name: str,
                     fps: float, frame_holder: dict):
    next_run = time.time()

    while True:
        now = time.time()
        with state.lock:
            if state.stop:
                break

        sleep_for = next_run - now
        if sleep_for > 0:
            time.sleep(sleep_for)
        next_run = time.time() + INTERVAL_SEC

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
# 6.  PER-VIDEO PROCESSING  (extracted so it's reusable)
# ══════════════════════════════════════════════

def process_video(video_path: str, detector,
                  video_index: int = None, video_total: int = None) -> int:
    """
    Opens and processes a single video file.
    Returns the number of frames saved, or -1 if the user pressed Q.
    video_index / video_total are only used for the folder-mode HUD label.
    """
    if not os.path.exists(video_path):
        print(f"\n[✗] Video not found: {video_path}")
        return 0

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[✗] Cannot open video: {video_path}")
        return 0

    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s   = total_frames / fps
    frame_delay  = 1.0 / fps
    video_name   = os.path.splitext(os.path.basename(video_path))[0]

    print(f"\n  Video    : {os.path.basename(video_path)}")
    print(f"  Duration : {duration_s:.1f}s  |  FPS: {fps:.1f}")

    state        = State()
    frame_holder = {"frame": None, "sec": 0.0}

    det_thread = threading.Thread(
        target=detection_worker,
        args=(state, detector, video_name, fps, frame_holder),
        daemon=True,
    )
    det_thread.start()

    frame_count = 0
    play_start  = time.time()
    quit_early  = False

    # label shown in top bar when processing a folder
    hud_label = os.path.basename(video_path) if video_index is not None else None

    while True:
        ret, frame = cap.read()

        if not ret or frame is None:
            print(f"\n  [✓] Finished: {os.path.basename(video_path)}")
            break

        frame_count += 1
        current_sec  = min(frame_count / fps, duration_s)

        with state.lock:
            frame_holder["frame"] = frame
            frame_holder["sec"]   = current_sec

        preview = cv2.resize(frame, (PREVIEW_WIDTH, PREVIEW_HEIGHT))

        oh, ow = frame.shape[:2]
        sx, sy = PREVIEW_WIDTH / ow, PREVIEW_HEIGHT / oh
        with state.lock:
            scaled_boxes = [[int(x1*sx), int(y1*sy), int(x2*sx), int(y2*sy)]
                            for x1, y1, x2, y2 in state.boxes]
            saved = state.saved
            flash = state.flash and time.time() < state.flash_until
            if not flash:
                state.flash = False

        preview = draw_overlay(
            preview, scaled_boxes, saved,
            current_sec, duration_s, flash,
            video_index=video_index,
            video_total=video_total,
            video_label=hud_label,
        )
        cv2.imshow("Human Frame Extractor", preview)

        elapsed  = time.time() - play_start
        expected = frame_count * frame_delay
        spare    = expected - elapsed
        wait_ms  = max(1, int(spare * 1000))

        key = cv2.waitKey(wait_ms) & 0xFF
        if key == ord('q'):
            print(f"\n  [!] Stopped early by user (Q pressed).")
            quit_early = True
            break

    # ── shutdown this video's thread ──────────
    with state.lock:
        state.stop = True

    cap.release()
    det_thread.join(timeout=3)

    with state.lock:
        final_saved = state.saved

    print(f"  Saved {final_saved} frame(s) from: {os.path.basename(video_path)}")
    return -1 if quit_early else final_saved


# ══════════════════════════════════════════════
# 7.  MAIN
# ══════════════════════════════════════════════

def collect_videos(folder: str) -> list:
    """Return sorted list of video file paths found in folder (non-recursive)."""
    if not os.path.isdir(folder):
        print(f"[✗] Folder not found: {folder}")
        return []
    videos = sorted(
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(VIDEO_EXTS)
    )
    return videos


def main():
    print("=" * 60)
    print("  Human Frame Extractor  — Smooth Preview")
    print("=" * 60)
    print(f"  Mode     : {'Folder  (' + VIDEO_FOLDER + ')' if PROCESS_ALL else 'Single  (' + VIDEO_PATH + ')'}")
    print(f"  Interval : detect every {INTERVAL_SEC}s")
    print(f"  Detector : {'YOLOv8' if USE_YOLO else 'HOG (built-in)'}")
    print(f"  Output   : {OUTPUT_DIR}")
    print(f"  Press Q in the preview window to skip / stop.")
    print("=" * 60)

    detector = load_detector(USE_YOLO)

    cv2.namedWindow("Human Frame Extractor", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Human Frame Extractor", PREVIEW_WIDTH, PREVIEW_HEIGHT)

    # ── Single-video mode ─────────────────────────────────────
    if not PROCESS_ALL:
        process_video(VIDEO_PATH, detector)

    # ── Folder mode ───────────────────────────────────────────
    else:
        videos = collect_videos(VIDEO_FOLDER)
        if not videos:
            print(f"[!] No video files found in: {VIDEO_FOLDER}")
            print(f"    Supported extensions: {', '.join(VIDEO_EXTS)}")
            cv2.destroyAllWindows()
            return

        print(f"\n  Found {len(videos)} video(s) to process:\n")
        for i, v in enumerate(videos, 1):
            print(f"    {i:>3}. {os.path.basename(v)}")
        print()

        grand_total = 0
        for idx, vpath in enumerate(videos, 1):
            print(f"\n{'─' * 60}")
            print(f"  [{idx}/{len(videos)}]  Processing: {os.path.basename(vpath)}")
            print(f"{'─' * 60}")

            result = process_video(vpath, detector,
                                   video_index=idx,
                                   video_total=len(videos))
            if result == -1:
                # user pressed Q — stop the whole batch
                print("\n[!] Batch stopped early by user.")
                break
            grand_total += result

        print(f"\n{'=' * 60}")
        print(f"  Batch complete!  Total frames saved: {grand_total}")
        print(f"  Output folder: {OUTPUT_DIR}")
        print("=" * 60)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()