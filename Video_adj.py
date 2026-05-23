import cv2
import os
import numpy as np
from PIL import Image, ImageEnhance

# ===== PATHS =====
input_video = r"C:\Users\udays\Downloads\T2E21.mp4 @danitecmovis.mp4"
output_video = r"C:\Users\udays\Downloads\T2E21.mp4"

# ===== SCALE FACTOR =====
scale_factor = 2.0  # 2x resolution (4x pixels)

# ===== ADJUSTMENTS =====
exposure_factor   = 0.70   # -30%
sharpness_factor  = 1.25   # +25%
shadows_factor    = 1.20   # +20%
highlights_factor = 1.30   # +30%
contrast_factor   = 1.20   # +20%

# ===== LOAD VIDEO =====
cap = cv2.VideoCapture(input_video)

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

new_width = int(width * scale_factor)
new_height = int(height * scale_factor)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_video, fourcc, fps, (new_width, new_height))

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # OpenCV → PIL
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame)

    # ===== ADJUSTMENTS (ORDER PRESERVED) =====
    img = ImageEnhance.Brightness(img).enhance(exposure_factor)
    img = ImageEnhance.Sharpness(img).enhance(sharpness_factor)
    img = ImageEnhance.Brightness(img).enhance(shadows_factor)
    img = ImageEnhance.Brightness(img).enhance(highlights_factor)
    img = ImageEnhance.Contrast(img).enhance(contrast_factor)

    # ===== UPSCALE =====
    img = img.resize((new_width, new_height), Image.LANCZOS)

    # PIL → OpenCV
    frame = np.array(img)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    out.write(frame)
    frame_count += 1

    if frame_count % 50 == 0:
        print(f"Processed {frame_count} frames")

cap.release()
out.release()

print("✅ Video processing completed successfully")