import os
import random
from PIL import Image
from moviepy.editor import ImageClip, concatenate_videoclips, vfx

# --- CONFIG ---
folder_path = r"E:\pics\Twitter"  # Your folder path
duration_per_image = 2       # seconds per slide
fade_duration = 0.5          # seconds for fade-in/out
target_height = 1080         # resize height
fps = 24                     # video frames per second

# --- Prepare resized images ---
resized_folder = os.path.join(folder_path, "temp_resized")
os.makedirs(resized_folder, exist_ok=True)

image_files = [f for f in os.listdir(folder_path)
               if f.lower().endswith((".jpg", ".jpeg", ".png", ".gif"))]

if not image_files:
    print("No images found in folder!")
    exit()

resized_image_files = []

print("Resizing images and applying random transitions...")

for i, f in enumerate(image_files, start=1):
    path = os.path.join(folder_path, f)
    try:
        img = Image.open(path)
        w, h = img.size
        new_width = int((target_height / h) * w)
        img_resized = img.resize((new_width, target_height), Image.Resampling.LANCZOS)
        resized_path = os.path.join(resized_folder, f"img_{i:04d}.png")
        img_resized.save(resized_path)
        resized_image_files.append(resized_path)
        print(f"Resized image {i}/{len(image_files)}: {f}")
    except Exception as e:
        print(f"Failed to process {f}: {e}")

# --- Create video clips with random transitions ---
clips = []

for file in resized_image_files:
    clip = ImageClip(file).set_duration(duration_per_image).set_fps(fps)

    # Randomly choose a transition effect
    transition = random.choice(["fade", "crossfade", "zoom_in", "zoom_out", "slide_left", "slide_right"])

    if transition == "fade":
        clip = clip.fadein(fade_duration).fadeout(fade_duration)
    elif transition == "crossfade":
        clip = clip.crossfadein(fade_duration)
    elif transition == "zoom_in":
        clip = clip.fx(vfx.resize, lambda t: 1 + 0.05 * t)  # zoom in slightly
    elif transition == "zoom_out":
        clip = clip.fx(vfx.resize, lambda t: 1 - 0.05 * t)  # zoom out slightly
    elif transition == "slide_left":
        clip = clip.set_position(lambda t: ("center", int(-200 * t)))  # slide left
    elif transition == "slide_right":
        clip = clip.set_position(lambda t: ("center", int(200 * t)))   # slide right

    clips.append(clip)

# Concatenate clips with compose to handle different sizes (zoom/slide)
video = concatenate_videoclips(clips, method="compose")
video.fps = fps

# --- Save video in the same folder ---
output_file = os.path.join(folder_path, "slideshow_random_transitions.mp4")
print(f"Creating slideshow video with random transitions and saving as:\n{output_file}")

video.write_videofile(output_file, codec="libx264", audio=False, threads=4, fps=fps)

print("Video saved successfully!")
