import os
folder = r"C:\Downloads\Nila Visit"
files = [f for f in os.listdir(folder)]
print("Files in folder:", files)
images = [f for f in files if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
print("Images detected:", images)
print("Total:", len(images))
