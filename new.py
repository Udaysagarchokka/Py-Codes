import os
import cv2
from PIL import Image
import numpy as np

input_folder = r"C:\Users\udays\Downloads\download.png"
output_folder = os.path.join(input_folder, "enhanced")
os.makedirs(output_folder, exist_ok=True)

for f in os.listdir(input_folder):
    if f.lower().endswith((".jpg", ".png", ".jpeg", ".bmp")):
        path = os.path.join(input_folder, f)
        img = Image.open(path).convert("RGB")
        # Pixel duplication
        img = img.resize((img.width*2, img.height*2), Image.NEAREST)
        # Convert to OpenCV for sharpening + denoise
        img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        # Denoise
        #img_cv = cv2.fastNlMeansDenoisingColored(img_cv, None, 10, 10, 7, 21)
        # Sharpen
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        img_cv = cv2.filter2D(img_cv, -1, kernel)

        # Back to PIL
        img = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))

        # Save
        out_path = os.path.join(output_folder, f)
        img.save(out_path)
        print("Saved:", out_path)
