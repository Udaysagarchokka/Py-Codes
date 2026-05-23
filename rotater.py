#!/usr/bin/env python3
"""
Rotate all images in a folder 90 degrees clockwise and save them.
"""

import sys
from pathlib import Path
from PIL import Image

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".tif", ".webp"}

# ── Paste your folder path here ──────────────────────────────────────────────
INPUT_FOLDER = r"C:\Users\udays\FE\sana"   # <-- change this
# ─────────────────────────────────────────────────────────────────────────────


def rotate_images(input_folder):
    input_path = Path(input_folder)

    if not input_path.exists():
        print(f"❌ Error: Folder '{input_folder}' does not exist.")
        sys.exit(1)

    if not input_path.is_dir():
        print(f"❌ Error: '{input_folder}' is not a directory.")
        sys.exit(1)

    out_path = input_path 
    out_path.mkdir(parents=True, exist_ok=True)

    image_files = [
        f for f in input_path.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not image_files:
        print(f"⚠️  No supported images found in '{input_folder}'.")
        print(f"   Supported formats: {', '.join(SUPPORTED_EXTENSIONS)}")
        sys.exit(0)

    print(f"📁 Input  : {input_path.resolve()}")
    print(f"📂 Output : {out_path.resolve()}")
    print(f"🖼️  Found  : {len(image_files)} image(s)\n")

    success, failed = 0, 0

    for img_file in sorted(image_files):
        try:
            with Image.open(img_file) as img:
                rotated = img.rotate(-90, expand=True)   # 90° clockwise
                rotated.save(out_path / img_file.name)
                print(f"  ✅ {img_file.name}")
                success += 1
        except Exception as e:
            print(f"  ❌ {img_file.name} — {e}")
            failed += 1

    print(f"\n{'─'*40}")
    print(f"✔ Rotated : {success} image(s)")
    if failed:
        print(f"✘ Failed  : {failed} image(s)")
    print(f"📂 Saved to: {out_path.resolve()}")


if __name__ == "__main__":
    rotate_images(INPUT_FOLDER)