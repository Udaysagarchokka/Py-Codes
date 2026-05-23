import cv2
import os
import re

# ===== CONFIG =====
FOLDER_PATH = r"E:\Completed"
OUTPUT_VIDEO = os.path.join(FOLDER_PATH, "Output")
FPS = 30
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
# ==================

# ─────────────────────────────────────────────
# FUNCTION: extract number from filename
# ─────────────────────────────────────────────
def extract_number(filename):
    match = re.search(r'\d+', filename)
    return int(match.group()) if match else -1

# ─────────────────────────────────────────────
# LOAD & SORT IMAGES NUMERICALLY
# ─────────────────────────────────────────────
images = [
    f for f in os.listdir(FOLDER_PATH)
    if f.lower().endswith(IMAGE_EXTENSIONS)
]

# sort by number in filename
images.sort(key=extract_number)

if not images:
    raise RuntimeError("No images found in the folder.")

# ─────────────────────────────────────────────
# INIT VIDEO
# ─────────────────────────────────────────────
first_frame = cv2.imread(os.path.join(FOLDER_PATH, images[0]))
if first_frame is None:
    raise RuntimeError("Failed to read first image.")

height, width = first_frame.shape[:2]

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, FPS, (width, height))

# ─────────────────────────────────────────────
# WRITE FRAMES
# ─────────────────────────────────────────────
for image_name in images:
    image_path = os.path.join(FOLDER_PATH, image_name)
    frame = cv2.imread(image_path)

    if frame is None:
        print(f"Skipping unreadable image: {image_name}")
        continue

    # duplicate frame (2x)
    writer.write(frame)
    writer.write(frame)

writer.release()

print("✅ Done!")
print(f"🎥 Video saved to: {OUTPUT_VIDEO}")
print("🔢 Images processed in true numeric order")