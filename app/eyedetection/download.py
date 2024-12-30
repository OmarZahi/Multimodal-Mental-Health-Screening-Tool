import cv2
import numpy as np
from ultralytics import YOLO
import os

def detect_eyes_and_features(frame, model):
    """
    Detect eyes and calculate blink rate and eye movement patterns.
    """
    results = model(frame)
    eye_features = []
    for r in results:
        for box in r.boxes:
            if int(box.cls[0]) == 0:  # Replace with the correct eye class index
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                confidence = float(box.conf[0])
                eye_features.append({
                    "bounding_box": (x1, y1, x2, y2),
                    "confidence": confidence
                })
    return eye_features

def calculate_blink_rate(eye_features, threshold=0.2):
    """
    Calculate blink rate based on bounding box height.
    """
    blink_count = 0
    for eye in eye_features:
        height = eye["bounding_box"][3] - eye["bounding_box"][1]
        width = eye["bounding_box"][2] - eye["bounding_box"][0]
        aspect_ratio = height / width
        if aspect_ratio < threshold:
            blink_count += 1
    return blink_count

def capture_image(frame, output_path="test_image.jpg"):
    """
    Save an image for the poster.
    """
    cv2.imwrite(output_path, frame)
    print(f"Test image saved to {output_path}")

def main():
    # Initialize YOLO model
    model_path = "models/yolov8n.pt"  # Replace with your YOLO model path
    yolo_model = YOLO(model_path)

    # Open webcam feed
    video_capture = cv2.VideoCapture(0)
    if not video_capture.isOpened():
        print("Error: Could not open webcam.")
        return

    try:
        frame_count = 0
        global_eye_features = []

        while True:
            ret, frame = video_capture.read()
            if not ret:
                break

            # Detect eyes and extract features
            eye_features = detect_eyes_and_features(frame, yolo_model)
            global_eye_features.extend(eye_features)

            # Calculate blink rate
            blink_rate = calculate_blink_rate(global_eye_features)

            # Annotate frame
            for eye in eye_features:
                x1, y1, x2, y2 = eye["bounding_box"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"Blink Rate: {blink_rate}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

            # Show frame
            cv2.imshow("Blink Rate and Eye Movement Patterns", frame)

            # Capture an image for the poster
            if frame_count == 50:  # Adjust to capture a specific frame
                capture_image(frame, output_path="poster_image.jpg")

            frame_count += 1

            # Exit on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except Exception as e:
        print(f"Error: {e}")
    finally:
        video_capture.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()