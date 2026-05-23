import cv2
import os
import time

# Paths
video_path = r"E:\New folder\Intro.mp4"
output_folder = r"C:\Downloads\SIFRA\Intro"
os.makedirs(output_folder, exist_ok=True)

# Open video
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Error: Cannot open video.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
capture_interval = 0.5                           # 0.1 seconds
frame_interval = int(fps * capture_interval)     # frames per 0.1s

frame_count = 0
saved_count = 0

# Playback speed: 2x → reduce waitKey delay
playback_speed = 4
wait_time = max(1, int(1000 / (fps * playback_speed)))  # ms per frame

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Show video in 2x speed
    cv2.imshow("Video Player (2x Speed)", frame)

    # Save frame every 0.1 seconds
    if frame_count % frame_interval == 0:
        filename = os.path.join(output_folder, f"frame_{saved_count}.png")
        cv2.imwrite(filename, frame)
        print("Saved:", filename)
        saved_count += 1

    frame_count += 1

    # Wait just enough for 2x playback speed
    if cv2.waitKey(wait_time) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Done!")
