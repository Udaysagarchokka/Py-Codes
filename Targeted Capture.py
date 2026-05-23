"""
Character Frame Capture Tool
==============================
Detects a specific person in a video using face recognition,
captures frames every 0.5s when they appear, and shows a live preview.

REQUIREMENTS (install once):
    pip install face_recognition opencv-python numpy Pillow

USAGE:
    1. Set REFERENCE_IMAGES_DIR  →  folder with your 50+ character photos
    2. Set VIDEO_PATH             →  path to your video file
    3. Run:  python character_frame_capture.py
"""

import cv2
import face_recognition
import numpy as np
import os
import time
from pathlib import Path
from datetime import timedelta

# ─────────────────────────────────────────────
#  ✏️  CONFIGURE THESE TWO PATHS
# ─────────────────────────────────────────────
REFERENCE_IMAGES_DIR = r"reference input"   # folder of your 50+ images
VIDEO_PATH           = r"input"     # video to scan
# ─────────────────────────────────────────────

OUTPUT_DIR            = r"output"     # where matched frames are saved
FRAME_INTERVAL_SEC    = 0.5                   # check / capture every 0.5 seconds
FACE_MATCH_TOLERANCE  = 0.50                  # lower = stricter (0.4–0.55 works well)
PREVIEW_SCALE         = 0.5                   # resize preview window (1.0 = full size)
DETECTION_MODEL       = "hog"                 # "hog" (fast/CPU) or "cnn" (accurate/GPU)


# ══════════════════════════════════════════════
#  STEP 1 – Load & encode reference images
# ══════════════════════════════════════════════

def load_reference_encodings(folder: str) -> list:
    """Return a list of face encodings from all images in *folder*."""
    encodings = []
    supported = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_files = [
        f for f in Path(folder).iterdir()
        if f.suffix.lower() in supported
    ]

    if not image_files:
        raise FileNotFoundError(f"No images found in: {folder}")

    print(f"\n📁 Loading {len(image_files)} reference images ...")
    failed = 0
    for img_path in image_files:
        img = face_recognition.load_image_file(str(img_path))
        encs = face_recognition.face_encodings(img)
        if encs:
            encodings.append(encs[0])
        else:
            failed += 1
            print(f"   ⚠  No face detected in {img_path.name}")

    print(f"   ✅ Loaded {len(encodings)} face encodings  "
          f"({'⚠ ' + str(failed) + ' images had no face' if failed else 'all clean'})")
    return encodings


# ══════════════════════════════════════════════
#  STEP 2 – Check if character is in a frame
# ══════════════════════════════════════════════

def character_is_present(frame_rgb, reference_encodings, tolerance, model):
    """
    Returns (found: bool, face_locations: list).
    face_locations is a list of (top, right, bottom, left) tuples.
    """
    locations = face_recognition.face_locations(frame_rgb, model=model)
    if not locations:
        return False, []

    encodings = face_recognition.face_encodings(frame_rgb, locations)
    for enc in encodings:
        distances = face_recognition.face_distance(reference_encodings, enc)
        if distances.min() <= tolerance:
            return True, locations

    return False, []


# ══════════════════════════════════════════════
#  STEP 3 – Draw overlay on preview frame
# ══════════════════════════════════════════════

def draw_overlay(frame_bgr, face_locations, timestamp, found):
    vis = frame_bgr.copy()

    # Draw bounding boxes around every detected face
    for (top, right, bottom, left) in face_locations:
        color = (0, 255, 0) if found else (100, 100, 100)
        cv2.rectangle(vis, (left, top), (right, bottom), color, 2)
        if found:
            cv2.putText(vis, "CHARACTER", (left, top - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Status banner at top
    status_text  = f"{'MATCH – frame saved' if found else 'not found'}  |  {timestamp}"
    banner_color = (0, 180, 0) if found else (30, 30, 180)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 36), banner_color, -1)
    cv2.putText(vis, status_text, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    return vis


# ══════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════

def main():
    # ── Validate paths ──────────────────────────
    if not os.path.isdir(REFERENCE_IMAGES_DIR):
        raise FileNotFoundError(f"Reference folder not found:\n  {REFERENCE_IMAGES_DIR}")
    if not os.path.isfile(VIDEO_PATH):
        raise FileNotFoundError(f"Video file not found:\n  {VIDEO_PATH}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Load reference encodings ────────────────
    ref_encodings = load_reference_encodings(REFERENCE_IMAGES_DIR)
    if not ref_encodings:
        raise RuntimeError("No usable face encodings found in reference images.")

    # ── Open video ──────────────────────────────
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s   = total_frames / fps
    step_frames  = max(1, int(fps * FRAME_INTERVAL_SEC))

    print(f"\n🎬 Video  : {Path(VIDEO_PATH).name}")
    print(f"   FPS    : {fps:.1f}   |   Frames: {total_frames}")
    print(f"   Length : {str(timedelta(seconds=int(duration_s)))}")
    print(f"   Step   : every {step_frames} frames ({FRAME_INTERVAL_SEC}s)")
    print(f"\n   Press  Q  to quit early\n")

    saved_count  = 0
    frame_idx    = 0
    t_start      = time.time()

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        # ── Only process every N-th frame ───────
        if frame_idx % step_frames == 0:
            timestamp_s = frame_idx / fps
            timestamp   = str(timedelta(seconds=int(timestamp_s)))

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            found, face_locs = character_is_present(
                frame_rgb, ref_encodings, FACE_MATCH_TOLERANCE, DETECTION_MODEL
            )

            # Save frame if character detected
            if found:
                fname = os.path.join(
                    OUTPUT_DIR,
                    f"frame_{frame_idx:07d}_t{timestamp.replace(':','-')}.jpg"
                )
                cv2.imwrite(fname, frame_bgr)
                saved_count += 1
                print(f"   Saved: {fname}  [{timestamp}]")

            # ── Live preview ─────────────────────
            preview = draw_overlay(frame_bgr, face_locs, timestamp, found)

            # Progress bar at bottom
            progress = frame_idx / max(total_frames, 1)
            bar_w    = int(preview.shape[1] * progress)
            h        = preview.shape[0]
            cv2.rectangle(preview, (0, h - 6), (bar_w, h), (0, 200, 255), -1)

            # Resize for display
            if PREVIEW_SCALE != 1.0:
                pw = int(preview.shape[1] * PREVIEW_SCALE)
                ph = int(preview.shape[0] * PREVIEW_SCALE)
                preview = cv2.resize(preview, (pw, ph))

            cv2.imshow("Character Frame Capture  [Q = quit]", preview)

        frame_idx += 1

        # Allow GUI to refresh; Q quits
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q'):
            print("\n  Stopped by user.")
            break

    # ── Cleanup ─────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()

    elapsed = time.time() - t_start
    print(f"\n{'─'*50}")
    print(f"Done!  Scanned {frame_idx} frames in {elapsed:.1f}s")
    print(f"Frames saved   : {saved_count}")
    print(f"Output folder  : {os.path.abspath(OUTPUT_DIR)}")
    print(f"{'─'*50}\n")


if __name__ == "__main__":
    main()