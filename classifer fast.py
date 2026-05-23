import cv2
import numpy as np
from pathlib import Path
from deepface import DeepFace

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
VIDEO_PATH = r"Input"

CAPTURE_INTERVAL = 0.5
CONFIDENCE_MIN = 60

OUTPUT_WIDTH = 1440
OUTPUT_HEIGHT = 1080

CAPTURE_FEMALE = True
CAPTURE_MALE = False

PNG_COMPRESSION = 9

FEMALE_DIR = Path("female")
MALE_DIR = Path("male")

FEMALE_DIR.mkdir(exist_ok=True)
MALE_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────
# FULL BODY CROP (UNCHANGED)
# ─────────────────────────────────────────────
def crop_and_resize(frame, region):
    H, W = frame.shape[:2]
    x, y, w, h = region

    pad_top = int(h * 0.20)
    pad_bottom = int(h * 6.00)
    pad_side = int(w * 1.50)

    x1 = max(0, x - pad_side)
    y1 = max(0, y - pad_top)
    x2 = min(W, x + w + pad_side)
    y2 = min(H, y + h + pad_bottom)

    cw, ch = x2 - x1, y2 - y1
    target_ratio = OUTPUT_WIDTH / OUTPUT_HEIGHT

    if cw / max(ch, 1) < target_ratio:
        new_w = int(ch * target_ratio)
        extra = new_w - cw
        x1 = max(0, x1 - extra // 2)
        x2 = min(W, x2 + extra - extra // 2)
    else:
        new_h = int(cw / target_ratio)
        extra = new_h - ch
        y1 = max(0, y1 - extra // 2)
        y2 = min(H, y2 + extra - extra // 2)

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        crop = frame[:]

    return cv2.resize(crop, (OUTPUT_WIDTH, OUTPUT_HEIGHT),
                      interpolation=cv2.INTER_LANCZOS4)

# ─────────────────────────────────────────────
# SAVE PNG LOSSLESS
# ─────────────────────────────────────────────
def save_png(img, path):
    cv2.imwrite(str(path), img,
                [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION])

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
cap = cv2.VideoCapture(VIDEO_PATH)

fps = cap.get(cv2.CAP_PROP_FPS)
interval = int(fps * CAPTURE_INTERVAL)

frame_count = 0
f_count = 0
m_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    if frame_count % interval != 0:
        continue

    try:
        results = DeepFace.analyze(
            frame,
            actions=["gender"],
            enforce_detection=False,
            detector_backend="opencv"  # lighter than retinaface
        )

        if isinstance(results, dict):
            results = [results]

    except Exception:
        continue

    for res in results:
        region = res.get("region", {})
        if not region:
            continue

        gender_scores = res["gender"]
        female_conf = gender_scores["Woman"]
        male_conf = gender_scores["Man"]

        if female_conf >= male_conf:
            gender = "Female"
            conf = female_conf
        else:
            gender = "Male"
            conf = male_conf

        if conf < CONFIDENCE_MIN:
            continue

        frame_1080 = crop_and_resize(
            frame,
            (region["x"], region["y"], region["w"], region["h"])
        )

        if gender == "Female" and CAPTURE_FEMALE:
            f_count += 1
            save_png(frame_1080, f"female/f_{f_count}.png")

        elif gender == "Male" and CAPTURE_MALE:
            m_count += 1
            save_png(frame_1080, f"male/m_{m_count}.png")

    print(f"Frame {frame_count} | F:{f_count} M:{m_count}")

cap.release()
print("Done")