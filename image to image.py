"""
Stable Diffusion Image-to-Image Pipeline
-----------------------------------------
Requirements:
    pip install diffusers transformers accelerate torch torchvision Pillow

HOW TO USE:
    Just edit the variables in the CONFIG section below and run:
        python img2img_sd.py
"""

import os
from datetime import datetime
from pathlib import Path

import torch
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image


# ─────────────────────────────────────────────
# ✏️  CONFIG — Edit these values directly
# ─────────────────────────────────────────────
INPUT_IMAGE   = r"C:\Users\udays\OneDrive\Pictures\Screenshots 1\Screenshot 2026-02-14 231803.png"   # Path to your input image
OUTPUT_FOLDER = r"C:\Users\udays\OneDrive\Pictures\Screenshots 1\1"     # Folder where results are saved
PROMPT        = "make the subject in the picture standup"

NEGATIVE_PROMPT = "blurry, low quality, deformed, ugly"  # Things to avoid

MODEL    = "runwayml/stable-diffusion-v1-5"  # HuggingFace model ID or local path
STRENGTH = 0.50   # 0.0 = keep original, 1.0 = completely new image (keep 0.4–0.6 to avoid black output)
STEPS    = 30     # More steps = better quality but slower
GUIDANCE = 7.5    # How strictly to follow the prompt (1–15, avoid going above 12)
SEED     = 42     # Change for different random results
COUNT    = 1      # Number of output images to generate
MAX_SIZE = 512    # Max width/height in pixels — keep at 512 for 4GB VRAM

# ─────────────────────────────────────────────


# ─────────────────────────────────────────────
# Load pipeline (cached after first run)
# ─────────────────────────────────────────────
def load_pipeline() -> StableDiffusionImg2ImgPipeline:
    print(f"[INFO] Loading model: {MODEL}")
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        MODEL,
        torch_dtype=torch.float16,
        safety_checker=None,
    )
    pipe = pipe.to("cuda")
    pipe.enable_attention_slicing(1)        # minimizes VRAM per attention step
    pipe.enable_sequential_cpu_offload()    # offloads unused layers to CPU (saves ~1.5GB VRAM)
    print("[INFO] Model loaded with memory optimizations.")
    return pipe


# ─────────────────────────────────────────────
# Resize image while preserving aspect ratio
# ─────────────────────────────────────────────
def resize_image(image: Image.Image, max_size: int = 512) -> Image.Image:
    w, h = image.size
    # Scale down so the longer side = max_size
    scale = min(max_size / w, max_size / h, 1.0)  # never upscale
    new_w = int(w * scale // 8) * 8   # must be divisible by 8 for SD
    new_h = int(h * scale // 8) * 8
    if (new_w, new_h) != (w, h):
        print(f"[INFO] Resized image from {w}x{h} → {new_w}x{new_h} (MAX_SIZE={max_size})")
    return image.resize((new_w, new_h), Image.LANCZOS)


# ─────────────────────────────────────────────
# Run img2img
# ─────────────────────────────────────────────
def run_img2img(pipe: StableDiffusionImg2ImgPipeline) -> list[str]:
    """
    Transform an input image using Stable Diffusion img2img.
    Reads all settings from the CONFIG section at the top of this file.
    Returns a list of saved output file paths.
    """
    # Load & preprocess input image — auto-resize to fit VRAM
    input_image = Image.open(INPUT_IMAGE).convert("RGB")
    input_image = resize_image(input_image, MAX_SIZE)

    w, h = input_image.size
    print(f"[INFO] Input image: {INPUT_IMAGE}  ({w}x{h})")
    print(f"[INFO] Prompt: {PROMPT}")
    print(f"[INFO] Strength: {STRENGTH} | Steps: {STEPS} | Guidance: {GUIDANCE}")

    # Prepare output directory
    out_dir = Path(OUTPUT_FOLDER)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []

    for i in range(COUNT):
        torch.cuda.empty_cache()   # free unused VRAM before each generation
        # NOTE: must use "cpu" generator when enable_sequential_cpu_offload() is active
        # Using "cuda" generator with cpu offload causes black image output
        generator = torch.Generator("cpu").manual_seed(SEED + i)

        result = pipe(
            prompt=PROMPT,
            negative_prompt=NEGATIVE_PROMPT,
            image=input_image,
            strength=STRENGTH,
            num_inference_steps=STEPS,
            guidance_scale=GUIDANCE,
            generator=generator,
        )

        output_image = result.images[0]

        # Build filename: timestamp + index
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename  = f"img2img_{timestamp}_{i+1:02d}.png"
        save_path = out_dir / filename

        output_image.save(save_path)
        saved_paths.append(str(save_path))
        print(f"[SAVED] {save_path}")

    return saved_paths


def main():
    # Validate input path
    if not os.path.isfile(INPUT_IMAGE):
        raise FileNotFoundError(f"Input image not found: {INPUT_IMAGE}")

    pipe = load_pipeline()
    saved = run_img2img(pipe)

    print(f"\n✅ Done! {len(saved)} image(s) saved to: {OUTPUT_FOLDER}")


if __name__ == "__main__":
    main()