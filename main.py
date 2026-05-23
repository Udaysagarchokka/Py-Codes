import cv2
import os

# Path to your video
video_path = r""

# Output folder for screenshots
output_folder = r""
cap = cv2.VideoCapture(video_path)
if not os.path.exists(output_folder):
    os.makedirs(output_folder)
os.makedirs(output_folder, exist_ok=True)

# Open the video
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Cannot open video.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)             # Video FPS
interval = 0.1                               # Save every 0.5s
frame_interval = int(fps * interval)         # Convert seconds → frames

frame_count = 0
saved_count = 1

while True:
    ret, frame = cap.read()
    if not ret:
        break  # End of video

    cv2.imshow("Video Player", frame)

    # Save a frame every 0.5 seconds
    if frame_count % frame_interval == 0:
        filename = os.path.join(output_folder, f"frame_{saved_count}.png")
        cv2.imwrite(filename, frame)
        print("Saved:", filename)
        saved_count += 1

    frame_count += 1

    # Press Q to exit early
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()