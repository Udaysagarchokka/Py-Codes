import os
import numpy as np
from PIL import Image

# ================= PATHS =================
input_folder = r"D:\CAR"
output_folder = r"D:\CAR\1"
os.makedirs(output_folder, exist_ok=True)

# ================= UPSCALE =================
scale_factor = 1.0

# =========================================================
# STEP 1 — CINEMATIC CURVE (SOFT, SAFE, NO BURN)
# =========================================================
curve_points = [
    (0, 12),     # lifted blacks (film look)
    (64, 70),    # gentle shadow lift
    (128, 135),  # mild midtone contrast
    (200, 220),  # highlight compression
    (255, 245)   # protected whites
]

def create_curve(points):
    x = np.array([p[0] for p in points])
    y = np.array([p[1] for p in points])
    curve = np.interp(np.arange(256), x, y)
    return curve.astype(np.uint8)

curve = create_curve(curve_points)

def apply_curve(img):
    arr = np.array(img)
    for c in range(3):               # apply same curve to R,G,B
        arr[:, :, c] = curve[arr[:, :, c]]
    return Image.fromarray(arr)

# =========================================================
# PROCESS BATCH (CURVES ONLY)
# =========================================================
images = sorted([
    f for f in os.listdir(input_folder)
    if f.lower().endswith((".jpg", ".jpeg", ".png", "cr2"))
])

for i, file in enumerate(images, start=1):
    img = Image.open(os.path.join(input_folder, file)).convert("RGB")

    # 1️⃣ Apply cinematic curve
    img = apply_curve(img)

    # 2️⃣ Upscale
    w, h = img.size
    img = img.resize(
        (int(w * scale_factor), int(h * scale_factor)),
        Image.LANCZOS
    )

    # 3️⃣ Save
    output_name = f"frame ({i}).png"
    img.save(
        os.path.join(output_folder, output_name),
        format="PNG",
        compress_level=0
    )

    print(f"Saved {output_name}")

print("✅ Curve-only processing completed.")
