"""
Real-Time Object & Person (Gender) Detection
=============================================
Requirements:
    pip install opencv-python ultralytics

Usage:
    # Webcam (default camera):
    python realtime_detector.py

    # Video file:
    python realtime_detector.py --source path/to/video.mp4

    # Specific camera index:
    python realtime_detector.py --source 1

Output:
    detection_log.txt  — timestamped log of every detection
"""

import cv2
import argparse
import os
from datetime import datetime
from ultralytics import YOLO

# ── Configuration ──────────────────────────────────────────────────────────────
LOG_FILE       = r"D:\New Text Document.txt"
CONF_THRESHOLD = 0.50          # minimum confidence to log a detection
GENDER_CLASSES = {"male", "female"}  # used for gender-specific labels
PERSON_CLASS   = "person"

# YOLOv8 model — 'yolov8n.pt' is the nano (fastest) variant.
# For higher accuracy use 'yolov8s.pt' or 'yolov8m.pt'.
YOLO_MODEL     = "yolov8n.pt"  # auto-downloaded on first run

# Gender detection model (lightweight OpenCV DNN)
# Will be downloaded automatically if not present
GENDER_MODEL_PROTO  = "deploy_gender.prototxt"
GENDER_MODEL_CAFFEMODEL = "gender_net.caffemodel"
GENDER_LIST = ["Male", "Female"]
GENDER_MEAN = (78.4263377603, 87.7689143744, 114.895847746)
# ──────────────────────────────────────────────────────────────────────────────


def download_gender_model():
    """Download the gender classification DNN weights if not present."""
    import urllib.request

    proto_url = (
        "https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/"
        "master/gender_net_definitions/deploy.prototxt"
    )
    weights_url = (
        "https://github.com/smahesh29/Gender-and-Age-Detection/raw/master/"
        "gender_net.caffemodel"
    )

    if not os.path.exists(GENDER_MODEL_PROTO):
        print("[INFO] Downloading gender prototxt …")
        urllib.request.urlretrieve(proto_url, GENDER_MODEL_PROTO)
    if not os.path.exists(GENDER_MODEL_CAFFEMODEL):
        print("[INFO] Downloading gender caffemodel (21 MB) …")
        urllib.request.urlretrieve(weights_url, GENDER_MODEL_CAFFEMODEL)


def load_gender_net():
    download_gender_model()
    return cv2.dnn.readNet(GENDER_MODEL_CAFFEMODEL, GENDER_MODEL_PROTO)


def predict_gender(face_img, gender_net):
    """Run gender inference on a cropped face region."""
    blob = cv2.dnn.blobFromImage(
        face_img, 1.0, (227, 227), GENDER_MEAN, swapRB=False
    )
    gender_net.setInput(blob)
    preds = gender_net.forward()
    idx = preds[0].argmax()
    return GENDER_LIST[idx], float(preds[0][idx])


def log_detection(writer, label: str, confidence: float):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    line = f"[{ts}]  {label:<30}  conf={confidence:.2f}"
    print(line)
    writer.write(line + "\n")
    writer.flush()


def draw_box(frame, x1, y1, x2, y2, label: str, color=(0, 200, 100)):
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
    cv2.putText(
        frame, label, (x1 + 2, y1 - 4),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA
    )


def run(source):
    # Load models
    print("[INFO] Loading YOLO model …")
    yolo = YOLO(YOLO_MODEL)

    print("[INFO] Loading gender model …")
    gender_net = load_gender_net()

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    print(f"[INFO] Source opened  |  FPS={fps:.1f}")
    print(f"[INFO] Logging detections → {LOG_FILE}\n")

    with open(LOG_FILE, "a", encoding="utf-8") as log:
        # ── Session header ──────────────────────────────────────────────────
        log.write(
            f"\n{'='*60}\n"
            f"SESSION START  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"SOURCE: {source}\n"
            f"{'='*60}\n"
        )

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[INFO] Stream ended.")
                break

            frame_idx += 1
            h, w = frame.shape[:2]

            # ── YOLO inference ──────────────────────────────────────────────
            results = yolo(frame, verbose=False)[0]

            for box in results.boxes:
                conf = float(box.conf[0])
                if conf < CONF_THRESHOLD:
                    continue

                cls_id = int(box.cls[0])
                cls_name = yolo.names[cls_id]
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # ── Person → gender detection ───────────────────────────────
                if cls_name == PERSON_CLASS:
                    # Crop face region (top-third of bounding box)
                    face_h = max(1, (y2 - y1) // 3)
                    fx1 = max(0, x1)
                    fy1 = max(0, y1)
                    fx2 = min(w, x2)
                    fy2 = min(h, y1 + face_h)

                    face_crop = frame[fy1:fy2, fx1:fx2]
                    if face_crop.size > 0:
                        try:
                            gender, g_conf = predict_gender(face_crop, gender_net)
                            label = f"{gender} ({g_conf:.0%})"
                            color = (255, 100, 50) if gender == "Male" else (50, 150, 255)
                        except Exception:
                            label = "Person"
                            color = (0, 200, 100)
                    else:
                        label = "Person"
                        color = (0, 200, 100)
                else:
                    label = f"{cls_name} ({conf:.0%})"
                    color = (0, 200, 100)

                draw_box(frame, x1, y1, x2, y2, label, color)
                log_detection(log, label, conf)

            # ── Overlay ─────────────────────────────────────────────────────
            ts_text = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
            cv2.putText(
                frame, ts_text, (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA
            )
            cv2.putText(
                frame, f"Frame {frame_idx}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA
            )

            cv2.imshow("Real-Time Detector  [Q to quit]", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[INFO] User quit.")
                break

        log.write(
            f"\nSESSION END  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        )

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[DONE] Log saved to → {LOG_FILE}")


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-Time Object & Gender Detector")
    parser.add_argument(
        "--source",
        default=0,
        help="Camera index (0, 1, …) or path to video file (default: 0)"
    )
    args = parser.parse_args()

    # Convert to int if it looks like a camera index
    try:
        source = int(args.source)
    except (ValueError, TypeError):
        source = args.source

    run(source)