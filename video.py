import os
import cv2
from ultralytics import YOLO

# === Paths - replace with yours  ===
model_path = "best.pt"   # Path to your model file
video_path = "video.mp4"                # Path to the input video
output_video_path = "output_video.mp4"  # Path to save the annotated video

# === Check that model and video files exist ===
assert os.path.exists(model_path), f"❌ Model not found: {model_path}"
assert os.path.exists(video_path), f"❌ Video not found: {video_path}"

# === Load YOLO-Pose model ===
model = YOLO(model_path)
print("✅ Model loaded successfully")

# === Open video ===
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

frame_count = 0
print("🔁 Running inference on video...")

# Define connections between keypoints (pairs of indices)
connections = [(0, 1), (1, 2), (2, 3), (3, 4)]

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run prediction
    results = model.predict(frame, verbose=False, iou=0.3, conf=0.3)

    if len(results) > 0:
        for r in results:
            # Draw bounding boxes for each detection
            if r.boxes is not None:
                for box in r.boxes.xyxy:
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (208, 224, 64), 2)

            # Draw keypoints if available
            if r.keypoints is None:
                continue

            for kp_set in r.keypoints.xy:
                # Draw circles for keypoints
                for idx, (x, y) in enumerate(kp_set):
                    if x > 0 and y > 0:  # Valid point
                        cv2.circle(frame, (int(x), int(y)), 5, (100, 100, 200), -1)

                # Draw skeleton connections
                for (start_idx, end_idx) in connections:
                    if start_idx < len(kp_set) and end_idx < len(kp_set):
                        x1, y1 = kp_set[start_idx]
                        x2, y2 = kp_set[end_idx]
                        if x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0:
                            cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (100, 220, 220) , 2)

    # Write annotated frame
    out.write(frame)
    frame_count += 1
    if frame_count % 100 == 0:
        print(f"🖼️ Processed frame {frame_count}")

cap.release()
out.release()
print(f"✅ Done! Annotated video saved to: {output_video_path}")
