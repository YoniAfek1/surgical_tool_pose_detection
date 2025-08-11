import os
import cv2
import time
from ultralytics import YOLO
import subprocess

video_dir = "/datashare/project/vids_tune"
base_model_path = "/home/student/SYSY/yolo_runs/part2/weights/best.pt"
base_output_dir = "/home/student/SYSY/Unlabeled_data"
models_output_dir = "/home/student/SYSY/yolo_runs"

def pseudo_label_video(video_path, model, save_dir_images, save_dir_labels, frame_skip=5):
    cap = cv2.VideoCapture(video_path)
    frame_idx = 0
    basename = os.path.splitext(os.path.basename(video_path))[0]

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_skip == 0:
            results = model.predict(frame, verbose=False)

            if len(results) == 0 or results[0].boxes is None or len(results[0].boxes) < 2:
                frame_idx += 1
                continue

            boxes = results[0].boxes
            confs = boxes.conf.cpu().numpy()
            if sum(conf >= 0.8 for conf in confs) < 2:
                frame_idx += 1
                continue

            kpts_xy = results[0].keypoints.xy.cpu().numpy()     
            kpts_conf = results[0].keypoints.conf.cpu().numpy()    

            image_name = f"{basename}_f{frame_idx}.jpg"
            label_name = image_name.replace(".jpg", ".txt")

            image_path = os.path.join(save_dir_images, image_name)
            label_path = os.path.join(save_dir_labels, label_name)

            if os.path.exists(image_path):
                frame_idx += 1
                continue

            cv2.imwrite(image_path, frame)

            with open(label_path, 'w') as f:
                for i, box in enumerate(boxes):
                    if i >= len(kpts_xy):
                        print(f"⚠️ No keypoints for detection {i} in {image_name}")
                        continue

                    cls = int(box.cls[0].item())
                    xywh = box.xywh[0].cpu().numpy()
                    x_center, y_center, w, h = xywh / [frame.shape[1], frame.shape[0], frame.shape[1], frame.shape[0]]
                    label_line = f"{cls} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}"

                    for j in range(kpts_xy.shape[1]):
                        x = kpts_xy[i, j, 0] / frame.shape[1]
                        y = kpts_xy[i, j, 1] / frame.shape[0]
                        v = 2
                        label_line += f" {x:.6f} {y:.6f} {v}"

                    f.write(label_line + "\n")

            print(f"✅ Saved: {image_name} and label")

        frame_idx += 1

    cap.release()


N = 3
for round_num in range(N):
    print(f"\n🔁 Starting round {round_num + 1}/{N}...")

    output_dir = os.path.join(base_output_dir, f"round_{round_num}")
    img_out = os.path.join(output_dir, "images")
    lbl_out = os.path.join(output_dir, "labels")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    prev_model_name = f"part3_finetuned_round{round_num - 1}"
    model_path = base_model_path if round_num == 0 else os.path.join(models_output_dir, prev_model_name, "weights", "best.pt")
    model = YOLO(model_path)

    # video_files = [f for f in os.listdir(video_dir) if f.endswith(".mp4")]
    video_files = [f for f in os.listdir(video_dir) if f.endswith("4_2_24_B_2_small.mp4")]
    for video_file in video_files:
        full_path = os.path.join(video_dir, video_file)
        print(f"🎥 Processing: {video_file}")
        pseudo_label_video(full_path, model, img_out, lbl_out)

    yaml_path = os.path.join(output_dir, "data.yaml")
    yaml_content = f"""path: {output_dir}
train: images
val: images
kpt_shape: [5, 3]
names:
  0: tool
"""
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    print(f"✅ data.yaml saved at {yaml_path}")

    run_name = f"part3_finetuned_round{round_num}"
    run_save_dir = os.path.join(models_output_dir, run_name)

    train_command = [
        "yolo", "pose", "train",
        f"model={model_path}",
        f"data={yaml_path}",
        "epochs=50",
        "imgsz=512",
        f"name={run_name}",
        f"project={models_output_dir}",
        "save=True"
    ]

    subprocess.run(train_command)
