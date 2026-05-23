import os
from PIL import Image, ImageEnhance

# ===== PATHS =====
input_folder = r"E:\DCIM\Kaavipriva\hairstyles"
output_folder = r"C:\Users\udays\Downloads\h\download.png"

os.makedirs(output_folder, exist_ok=True)

# ===== RESOLUTION MULTIPLIER =====
# 2.0 = double width & height (4x pixels)
# 3.0 = triple width & height (9x pixels)
scale_factor = 1

# ===== ADJUSTMENT FACTORS =====
exposure_factor   = 0.70   # -30%
sharpness_factor  = 1.25   # +25%
shadows_factor    = 1.20   # +20%
highlights_factor = 1.30   # +30%
contrast_factor   = 1.20   # +20%

# ===== LOAD IMAGES =====
image_files = sorted([
    f for f in os.listdir(input_folder)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])

for index, filename in enumerate(image_files, start=1):
    img_path = os.path.join(input_folder, filename)
    img = Image.open(img_path).convert("RGB")

    # ===== IMAGE ADJUSTMENTS (ORDER MATTERS) =====
    img = ImageEnhance.Brightness(img).enhance(exposure_factor)   # Exposure
    img = ImageEnhance.Sharpness(img).enhance(sharpness_factor)  # Sharpness
    img = ImageEnhance.Brightness(img).enhance(shadows_factor)   # Shadows
    img = ImageEnhance.Brightness(img).enhance(highlights_factor)# Highlights
    img = ImageEnhance.Contrast(img).enhance(contrast_factor)    # Contrast

    # ===== UPSCALE RESOLUTION =====
    width, height = img.size
    new_size = (int(width * scale_factor), int(height * scale_factor))
    img = img.resize(new_size, Image.LANCZOS)

    # ===== SAVE LOSSLESS =====
    output_name = f"frame ({index}).png"
    output_path = os.path.join(output_folder, output_name)
    img.save(output_path, format="PNG", compress_level=0)

    print(f"Saved: {output_name} | Resolution: {new_size}")

print("✅ All images processed at full quality.")