import os
from pathlib import Path

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
FOLDER_PATH = r"C:\Users\udays\FE\sana"   # current folder (change if needed)

# Supported image formats
EXTENSIONS = [".png", ".jpg", ".jpeg"]

# ─────────────────────────────────────────────
# GET START INDEX FROM USER
# ─────────────────────────────────────────────
start_index = 0

folder = Path(FOLDER_PATH)

# ─────────────────────────────────────────────
# GET & SORT FILES
# ─────────────────────────────────────────────
files = [f for f in folder.iterdir() if f.suffix.lower() in EXTENSIONS]

# Sort naturally (important)
files.sort()

# ─────────────────────────────────────────────
# STEP 1: TEMP RENAME (avoid overwrite conflict)
# ─────────────────────────────────────────────
temp_files = []
for i, file in enumerate(files):
    temp_name = folder / f"temp_{i}{file.suffix}"
    file.rename(temp_name)
    temp_files.append(temp_name)

# ─────────────────────────────────────────────
# STEP 2: FINAL RENAME WITH INDEX
# ─────────────────────────────────────────────
current_index = start_index

for file in temp_files:
    new_name = folder / f"{current_index}{file.suffix}"
    file.rename(new_name)
    current_index += 1

print("Renaming completed.")