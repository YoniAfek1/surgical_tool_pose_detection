import os
import cv2
from ultralytics import YOLO

# === Paths - replace with yours ===
model_path = "best.pt"   # Path to your model file
image_path = "image.png"                # Path to the input image
output_image_path = "output_image.jpg"  # Path to save the annotated image

# === Check that model and image files exist ===
assert os.path.exists(model_path), f"❌ Model not found: {model_path}"
assert os.path.exists(image_path), f"❌ Image not found: {image_path}"

# === Load YOLO-Pose model ===
model = YOLO(model_path)
print("✅ Model loaded successfully")

# === Read the image ===
frame = cv2.imread(image_path)

# === Run prediction ===
results = model.predict(frame, verbose=False, iou=0.3, conf=0.3)

# === Define keypoint connections (pairs of indices) ===
connections = [(0, 1), (1, 2), (2, 3), (3, 4)]

# === Draw results ===
if len(results) > 0:
    for r in results:
        # Draw bounding boxes
        if r.boxes is not None:
            for box in r.boxes.xyxy:
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (208, 224, 64), 2)

        # Draw keypoints
        if r.keypoints is None:
            continue

        for kp_set in r.keypoints.xy:
            # Draw keypoint circles
            for idx, (x, y) in enumerate(kp_set):
                if x > 0 and y > 0:
                    cv2.circle(frame, (int(x), int(y)), 5, (100, 100, 200), -1)
            # Draw skeleton connections
            for (start_idx, end_idx) in connections:
                if start_idx < len(kp_set) and end_idx < len(kp_set):
                    x1, y1 = kp_set[start_idx]
                    x2, y2 = kp_set[end_idx]
                    if x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0:
                        cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (100, 220, 220), 2)

# === Save the annotated image ===
cv2.imwrite(output_image_path, frame)
print(f"✅ Done! Annotated image saved to: {output_image_path}")
