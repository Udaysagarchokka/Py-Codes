import os
import cv2
from PIL import Image
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet
import torch

# --------------------------------------------------------
# 1. Pixel Duplication Upscale (Nearest Neighbor)
#    (updated for new Pillow versions)
# --------------------------------------------------------
try:
    # Pillow >= 10
    RESAMPLE_NEAREST = Image.Resampling.NEAREST
except AttributeError:
    # Older Pillow
    RESAMPLE_NEAREST = Image.NEAREST


def pixel_duplicate(img, scale_factor=2):
    return img.resize(
        (img.width * scale_factor, img.height * scale_factor),
        resample=RESAMPLE_NEAREST
    )


# --------------------------------------------------------
# 2. Sharpening filter
# --------------------------------------------------------
def sharpen(img_cv):
    kernel = np.array([[0, -1, 0],
                       [-1,  5, -1],
                       [0, -1, 0]], dtype=np.float32)
    return cv2.filter2D(img_cv, -1, kernel)


# --------------------------------------------------------
# 3. Noise reduction
# --------------------------------------------------------
def denoise(img_cv):
    return cv2.fastNlMeansDenoisingColored(img_cv, None, 10, 10, 7, 21)


# --------------------------------------------------------
# 4. AI Super-resolution (Real-ESRGAN)
#    Proper RealESRGANer setup (no load_weights/predict)
# --------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# RRDBNet backbone (x4 model, same as official Real-ESRGAN script)
rrdb_model = RRDBNet(
    num_in_ch=3,
    num_out_ch=3,
    num_feat=64,
    num_block=23,
    num_grow_ch=32,
    scale=4
)

# Path to your weights file
MODEL_PATH = "RealESRGAN_x4.pth"  # make sure this file exists in the same folder

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(f"Model weights not found: {MODEL_PATH}")

upsampler = RealESRGANer(
    scale=4,
    model_path=MODEL_PATH,
    model=rrdb_model,
    tile=0,
    tile_pad=10,
    pre_pad=0,
    half=torch.cuda.is_available()  # use half precision only if CUDA is available
)


def ai_super_resolution(img_cv):
    """
    img_cv: OpenCV BGR image (uint8)
    returns: enhanced OpenCV BGR image
    """
    output, _ = upsampler.enhance(img_cv, outscale=4)
    return output


# --------------------------------------------------------
# 5. Full enhancement pipeline per image
# --------------------------------------------------------
def process_image(filepath, out_folder):

    filename = os.path.basename(filepath)
    print(f"Processing {filename} ...")

    # Load as RGB
    img = Image.open(filepath).convert("RGB")

    # 1. Pixel duplication (PIL)
    img = pixel_duplicate(img, scale_factor=2)

    # Convert to OpenCV (BGR) for filtering
    img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    # 2. Noise reduction
    img_cv = denoise(img_cv)

    # 3. Sharpen
    img_cv = sharpen(img_cv)

    # 4. AI Super resolution (works directly on BGR)
    img_cv = ai_super_resolution(img_cv)

    # Back to PIL for saving
    img_out = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))

    # Save output
    out_path = os.path.join(out_folder, filename)
    img_out.save(out_path)

    print(f"Saved: {out_path}")
    return out_path


# --------------------------------------------------------
# 6. Multi-thread batch processing
# --------------------------------------------------------
def enhance_folder(input_folder, threads=4):

    output_folder = os.path.join(input_folder, "enhanced")
    os.makedirs(output_folder, exist_ok=True)

    images = [
        os.path.join(input_folder, f)
        for f in os.listdir(input_folder)
        if f.lower().endswith((".jpg", ".png", ".jpeg", ".bmp"))
    ]

    # Don't shadow built-in 'exec'
    with ThreadPoolExecutor(max_workers=threads) as executor:
        executor.map(lambda f: process_image(f, output_folder), images)

    print("\nALL DONE!")


# --------------------------------------------------------
# RUN SCRIPT
# --------------------------------------------------------
if __name__ == "__main__":
    enhance_folder(r"D:\CAR\1\1", threads=8)
