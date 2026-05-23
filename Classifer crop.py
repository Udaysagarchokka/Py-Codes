"""
Gender Classifier from Video  —  Frame Capture Edition
=======================================================
• Samples one frame every 0.5 seconds of video time
• Runs DeepFace (RetinaFace detector + VGG-Face) on each sampled frame
• Saves the FULL frame (4:3 auto-cropped, upscaled to 1080p) to:
      female/  ← frames where a female is detected
      male/    ← frames where a male is detected
• Gender capture can be toggled ON/OFF via CAPTURE_FEMALE / CAPTURE_MALE
• Live preview with colour-coded bounding boxes + HUD

Requirements (run once):
    pip install deepface tf-keras opencv-python pillow tqdm

Run in PyCharm:
    python gender_classifier.py
    Then type the video path when prompted, or set VIDEO_PATH below.
"""

import os
import sys
import time
import cv2
import numpy as np
from pathlib import Path

from tqdm import tqdm

# ══════════════════════════════════════════════════════════════════════════════
#  USER CONFIG  — edit these lines to control behaviour
# ══════════════════════════════════════════════════════════════════════════════

VIDEO_PATH       = r"Input"       # Leave blank → prompted at runtime

# ── Gender capture toggles ───────────────────────────────────────────────────
#    Set to False to skip saving that gender entirely
CAPTURE_FEMALE   = True     # female = True  → save female frames
CAPTURE_MALE     = False     # male   = True  → save male   frames

# ── Capture & quality settings ───────────────────────────────────────────────
CAPTURE_INTERVAL = 0.1      # Save a frame every N seconds of video time
CONFIDENCE_MIN   = 60       # % confidence threshold to accept a prediction
SAVE_FORMAT      = ".png"   # ".jpg" or ".png"
JPEG_QUALITY     = 93       # JPEG quality 0-100  (only used for .jpg)

# ── Output resolution ────────────────────────────────────────────────────────
OUTPUT_WIDTH     = 1440     # Saved frame width  in pixels  (4:3 → height = 1080)
OUTPUT_HEIGHT    = 1080     # Saved frame height in pixels

# ── Preview window ───────────────────────────────────────────────────────────
PREVIEW_SCALE    = 0.35     # Scale of the live preview window (1.0 = full size)

# ══════════════════════════════════════════════════════════════════════════════

CROP_RATIO = (OUTPUT_WIDTH, OUTPUT_HEIGHT)   # derived from output size (4:3)

FEMALE_DIR = Path("female")
MALE_DIR   = Path("male")

# Only create folders for enabled genders
if CAPTURE_FEMALE:
    FEMALE_DIR.mkdir(exist_ok=True)
if CAPTURE_MALE:
    MALE_DIR.mkdir(exist_ok=True)

# ── Colours (BGR) ─────────────────────────────────────────────────────────────
CLR_FEMALE   = (219, 112, 219)   # orchid / pink-purple
CLR_MALE     = ( 45, 185,  80)   # green
CLR_SKIPPED  = ( 80,  80, 200)   # blue — detected but capture disabled
CLR_UNKNOWN  = (120, 120, 120)   # grey  — below confidence threshold
CLR_BG       = ( 18,  18,  28)   # dark panel background


# ══════════════════════════════════════════════════════════════════════════════
#  AUTO-INSTALL DeepFace
# ══════════════════════════════════════════════════════════════════════════════
def _import_deepface():
    try:
        from deepface import DeepFace
        return DeepFace
    except ImportError:
        print("\n[!] DeepFace not found — installing now ...")
        import subprocess
        subprocess.check_call([
            sys.executable, "-m", "pip", "install",
            "deepface", "tf-keras", "pillow", "tqdm", "-q"
        ])
        from deepface import DeepFace
        return DeepFace


# ══════════════════════════════════════════════════════════════════════════════
#  FULL-BODY CROP  →  resize to OUTPUT resolution
# ══════════════════════════════════════════════════════════════════════════════
def crop_and_resize(frame: np.ndarray, region: dict) -> np.ndarray:
    """
    Uses the detected face bounding box as an anchor to estimate the
    full-body region, then crops and resizes to OUTPUT_WIDTH x OUTPUT_HEIGHT.

    Body estimation logic:
      • Face height (h) is roughly 1/7 of total body height on average.
      • We extend UPWARD by ~20% of face height (small head-room above hair).
      • We extend DOWNWARD by 6× face height to reach the feet.
      • We extend SIDEWAYS by 1.5× face width on each side for arm room.
      • The crop is then forced to the 4:3 OUTPUT ratio by symmetrically
        expanding whichever dimension is too small.
      • Finally the crop is upscaled with Lanczos for best quality.
    """
    H, W = frame.shape[:2]
    x, y, w, h = region["x"], region["y"], region["w"], region["h"]

    # ── Step 1: estimate full-body bounding box from face position ────────
    pad_top    = int(h * 0.20)   # small gap above the head
    pad_bottom = int(h * 6.00)   # ~6× face height reaches feet
    pad_side   = int(w * 1.50)   # generous side room for arms/shoulders

    x1 = max(0, x - pad_side)
    y1 = max(0, y - pad_top)
    x2 = min(W, x + w + pad_side)
    y2 = min(H, y + h + pad_bottom)

    cw, ch = x2 - x1, y2 - y1

    # ── Step 2: enforce OUTPUT aspect ratio (4:3 default) ─────────────────
    target_ratio = OUTPUT_WIDTH / OUTPUT_HEIGHT   # e.g. 1440/1080 = 1.333

    if cw / max(ch, 1) < target_ratio:
        # Crop is too tall → expand width symmetrically
        new_w = int(ch * target_ratio)
        extra = new_w - cw
        x1    = max(0, x1 - extra // 2)
        x2    = min(W, x2 + extra - extra // 2)
    else:
        # Crop is too wide → expand height symmetrically
        new_h = int(cw / target_ratio)
        extra = new_h - ch
        y1    = max(0, y1 - extra // 2)
        y2    = min(H, y2 + extra - extra // 2)

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        crop = frame[:]   # fallback: whole frame

    # ── Step 3: resize to exactly OUTPUT_WIDTH x OUTPUT_HEIGHT (Lanczos) ──
    resized = cv2.resize(crop, (OUTPUT_WIDTH, OUTPUT_HEIGHT),
                         interpolation=cv2.INTER_LANCZOS4)
    return resized


# ══════════════════════════════════════════════════════════════════════════════
#  DRAWING HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def draw_rounded_rect(img, x1, y1, x2, y2, color, r=10, t=2):
    """Draw a rounded rectangle on img in-place."""
    cv2.line(img, (x1+r, y1), (x2-r, y1), color, t)
    cv2.line(img, (x1+r, y2), (x2-r, y2), color, t)
    cv2.line(img, (x1, y1+r), (x1, y2-r), color, t)
    cv2.line(img, (x2, y1+r), (x2, y2-r), color, t)
    cv2.ellipse(img, (x1+r, y1+r), (r, r), 180,  0, 90, color, t)
    cv2.ellipse(img, (x2-r, y1+r), (r, r), 270,  0, 90, color, t)
    cv2.ellipse(img, (x1+r, y2-r), (r, r),  90,  0, 90, color, t)
    cv2.ellipse(img, (x2-r, y2-r), (r, r),   0,  0, 90, color, t)


def draw_hud(frame, stats: dict, next_cap_sec: float, proc_fps: float):
    """Draw semi-transparent bottom HUD bar + proportion colour strip."""
    H, W = frame.shape[:2]

    # Semi-transparent dark bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, H-68), (W, H), CLR_BG, -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    # Capture-mode indicator tags
    fem_tag = "FEMALE:ON " if CAPTURE_FEMALE else "FEMALE:OFF"
    mal_tag = "MALE:ON  " if CAPTURE_MALE   else "MALE:OFF "

    line1 = (f"  {fem_tag}  {mal_tag}  |  "
             f"Video: {stats['video_sec']:.1f}s  |  "
             f"Next capture @ {next_cap_sec:.1f}s  |  "
             f"FPS: {proc_fps:.1f}  |  [Q] Quit")
    line2 = (f"  Saved → Female: {stats['female']:>4}   Male: {stats['male']:>4}   "
             f"Skipped (toggle off): {stats['skipped']:>4}   "
             f"Low-conf: {stats['low_conf']:>4}")

    cv2.putText(frame, line1, (8, H-38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, line2, (8, H-14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)

    # Proportion strip at very bottom (only active genders)
    total = max(stats["female"] + stats["male"], 1)
    if CAPTURE_FEMALE and CAPTURE_MALE:
        fem_w = int(W * stats["female"] / total)
        cv2.rectangle(frame, (0, H-5), (fem_w, H), CLR_FEMALE, -1)
        cv2.rectangle(frame, (fem_w, H-5), (W, H), CLR_MALE, -1)
    elif CAPTURE_FEMALE:
        cv2.rectangle(frame, (0, H-5), (W, H), CLR_FEMALE, -1)
    elif CAPTURE_MALE:
        cv2.rectangle(frame, (0, H-5), (W, H), CLR_MALE, -1)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    DeepFace = _import_deepface()

    # ── Validate toggle config ─────────────────────────────────────────────
    if not CAPTURE_FEMALE and not CAPTURE_MALE:
        sys.exit("[!] Both CAPTURE_FEMALE and CAPTURE_MALE are False — nothing to do.")

    # ── Video path ─────────────────────────────────────────────────────────
    video_path = VIDEO_PATH.strip()
    if not video_path:
        video_path = input("\nEnter video file path: ").strip().strip('"\'')

    if not os.path.isfile(video_path):
        sys.exit(f"[!] File not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit("[!] Cannot open video.")

    vid_fps         = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s      = total_frames / vid_fps
    capture_every_n = max(1, int(round(vid_fps * CAPTURE_INTERVAL)))

    print(f"\n  Opened   : {video_path}")
    print(f"  Duration : {duration_s:.1f}s  |  {total_frames} frames  |  {vid_fps:.2f} fps")
    print(f"  Sampling : every {CAPTURE_INTERVAL}s = 1 frame per {capture_every_n} frames")
    print(f"  Output   : {OUTPUT_WIDTH}x{OUTPUT_HEIGHT} px  (4:3 crop → {SAVE_FORMAT})")
    print(f"  Capture  : female={'ON' if CAPTURE_FEMALE else 'OFF'}  "
          f"male={'ON' if CAPTURE_MALE else 'OFF'}")
    print(f"  Est. captures : ~{int(duration_s / CAPTURE_INTERVAL)}\n")

    stats = {
        "frame":    0,
        "female":   0,
        "male":     0,
        "skipped":  0,   # detected but that gender's toggle is OFF
        "low_conf": 0,   # detected but confidence too low
        "video_sec": 0.0,
    }

    next_capture_frame = capture_every_n
    next_capture_sec   = CAPTURE_INTERVAL
    proc_fps           = 0.0
    t_last             = time.time()
    last_results       = []   # keep last detections for smooth preview

    pbar = tqdm(total=total_frames, unit="fr", dynamic_ncols=True,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        stats["frame"]     += 1
        stats["video_sec"]  = stats["frame"] / vid_fps
        pbar.update(1)

        preview    = frame.copy()
        do_capture = (stats["frame"] >= next_capture_frame)

        # ── Capture point ─────────────────────────────────────────────────
        if do_capture:
            next_capture_frame += capture_every_n
            next_capture_sec   += CAPTURE_INTERVAL

            # Detect faces + classify gender
            try:
                results = DeepFace.analyze(
                    frame,
                    actions=["gender"],
                    detector_backend="retinaface",
                    enforce_detection=False,
                    silent=True,
                )
                if isinstance(results, dict):
                    results = [results]
            except Exception:
                results = []

            last_results = results

            for res in results:
                region = res.get("region", {})
                if not region or region.get("w", 0) < 25:
                    continue

                gender_scores = res.get("gender", {})
                w_conf = gender_scores.get("Woman", 0)
                m_conf = gender_scores.get("Man",   0)

                if w_conf >= m_conf:
                    gender, conf = "female", w_conf
                else:
                    gender, conf = "male",   m_conf

                # ── Low confidence → skip ────────────────────────────────
                if conf < CONFIDENCE_MIN:
                    stats["low_conf"] += 1
                    continue

                # ── Check capture toggle for this gender ─────────────────
                if gender == "female" and not CAPTURE_FEMALE:
                    stats["skipped"] += 1
                    continue   # female capture is OFF

                if gender == "male" and not CAPTURE_MALE:
                    stats["skipped"] += 1
                    continue   # male capture is OFF

                # ── Crop → resize to 1080p → save ─────────────────────────
                save_dir = FEMALE_DIR if gender == "female" else MALE_DIR
                frame_1080 = crop_and_resize(frame, region)

                stats[gender] += 1
                mm  = int(stats["video_sec"]) // 60
                ss  = int(stats["video_sec"]) % 60
                cnt = stats[gender]
                fname = save_dir / f"{gender}_{mm:02d}m{ss:02d}s_{cnt:04d}{SAVE_FORMAT}"

                if SAVE_FORMAT == ".jpg":
                    cv2.imwrite(str(fname), frame_1080,
                                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                else:
                    cv2.imwrite(str(fname), frame_1080)

                pbar.set_postfix(F=stats["female"], M=stats["male"],
                                 skip=stats["skipped"])

        # ── Draw detections on preview ────────────────────────────────────
        for res in last_results:
            region = res.get("region", {})
            if not region or region.get("w", 0) < 25:
                continue

            gender_scores = res.get("gender", {})
            w_conf = gender_scores.get("Woman", 0)
            m_conf = gender_scores.get("Man",   0)
            gender = "female" if w_conf >= m_conf else "male"
            conf   = w_conf   if w_conf >= m_conf else m_conf

            # Pick box colour based on state
            if conf < CONFIDENCE_MIN:
                clr      = CLR_UNKNOWN
                box_label = f"{gender.upper()}  {conf:.0f}%  LOW"
            elif (gender == "female" and not CAPTURE_FEMALE) or \
                 (gender == "male"   and not CAPTURE_MALE):
                clr      = CLR_SKIPPED
                box_label = f"{gender.upper()}  {conf:.0f}%  SKIP"
            else:
                clr      = CLR_FEMALE if gender == "female" else CLR_MALE
                box_label = f"{gender.upper()}  {conf:.0f}%"

            x, y, w, h = region["x"], region["y"], region["w"], region["h"]
            draw_rounded_rect(preview, x, y, x+w, y+h, clr, r=8, t=2)

            (lw, lh), _ = cv2.getTextSize(box_label,
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(preview, (x, y-lh-8), (x+lw+8, y), clr, -1)
            cv2.putText(preview, box_label, (x+4, y-4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)

            # "SAVED 1080p" flash when this exact frame was captured
            if do_capture and conf >= CONFIDENCE_MIN:
                capture_on = (gender == "female" and CAPTURE_FEMALE) or \
                             (gender == "male"   and CAPTURE_MALE)
                if capture_on:
                    cv2.putText(preview, f"SAVED  {OUTPUT_WIDTH}x{OUTPUT_HEIGHT}",
                                (x, y+h+22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, clr, 2,
                                cv2.LINE_AA)

        # ── FPS calc ──────────────────────────────────────────────────────
        now = time.time()
        if now - t_last >= 0.8:
            proc_fps = capture_every_n / max(now - t_last, 1e-9)
            t_last   = now

        # ── HUD + show ────────────────────────────────────────────────────
        draw_hud(preview, stats, next_capture_sec, proc_fps)
        disp = cv2.resize(preview, (
            int(preview.shape[1] * PREVIEW_SCALE),
            int(preview.shape[0] * PREVIEW_SCALE)
        ))
        cv2.imshow("Gender Classifier  [Q to quit]", disp)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            print("\n[i] Stopped by user.")
            break

    pbar.close()
    cap.release()
    cv2.destroyAllWindows()

    # ── Summary ───────────────────────────────────────────────────────────
    print(f"\n{'─'*56}")
    print(f"  Done!  Output resolution : {OUTPUT_WIDTH}x{OUTPUT_HEIGHT}px")
    print(f"  Female captured : {stats['female']:>4}  (toggle: {'ON' if CAPTURE_FEMALE else 'OFF'})")
    print(f"  Male   captured : {stats['male']:>4}  (toggle: {'ON' if CAPTURE_MALE   else 'OFF'})")
    print(f"  Skipped (toggle OFF)  : {stats['skipped']:>4}")
    print(f"  Skipped (low conf)    : {stats['low_conf']:>4}")
    if CAPTURE_FEMALE:
        print(f"  female/ → {FEMALE_DIR.resolve()}")
    if CAPTURE_MALE:
        print(f"  male/   → {MALE_DIR.resolve()}")
    print(f"{'─'*56}\n")


if __name__ == "__main__":
    main()