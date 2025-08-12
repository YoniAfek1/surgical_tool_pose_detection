import os
from glob import glob
from ultralytics import YOLO
import yaml

# ==============================
# Step 0: Paths (use existing split, no "mini")
# ==============================
BASE = "/home/student/SYSY/train_val_split"
train_images = os.path.join(BASE, "train", "images")
train_labels = os.path.join(BASE, "train", "labels")
val_images   = os.path.join(BASE, "val",   "images")
val_labels   = os.path.join(BASE, "val",   "labels")

# ==============================
# Step 1: Sanity checks
# ==============================
def assert_dir(path: str, desc: str):
    assert os.path.isdir(path), f"❌ Missing {desc}: {path}"

assert_dir(train_images, "train images dir")
assert_dir(train_labels, "train labels dir")
assert_dir(val_images,   "val images dir")
assert_dir(val_labels,   "val labels dir")

# ==============================
# Step 2: Create dataset YAML
#    - Adjust nc/names/kpt_shape to your dataset
# ==============================
data_yaml_path = "/home/student/SYSY/keypoint_dataset.yaml"

yaml_data = {
    # Ultralytics can accept string paths to the images folder of each split
    "train": train_images,
    "val": val_images,
    "nc": 1,                 # number of object classes
    "names": [""],           # class names (single class with empty name)
    "kpt_shape": [5, 3],     # (num_keypoints, dims) -> e.g., 5 keypoints, (x,y,visibility)
    "roboflow": None
}

os.makedirs(os.path.dirname(data_yaml_path), exist_ok=True)
with open(data_yaml_path, "w") as f:
    yaml.dump(yaml_data, f)
print(f"📄 Created dataset YAML at: {data_yaml_path}")

# Validate YAML
with open(data_yaml_path, "r") as f:
    yml = yaml.safe_load(f)
    assert "train" in yml and "val" in yml and "names" in yml and "kpt_shape" in yml, \
        "❌ YAML missing keys (train/val/names/kpt_shape)"
print(f"✅ YAML OK | classes={yml['nc']} names={yml['names']} kpt_shape={yml['kpt_shape']}")

# ==============================
# Step 3: Load base model (download if absent)
# ==============================
model_name = "yolo11x-pose.pt"
model_path = f"/home/student/SYSY/{model_name}"

if not os.path.exists(model_path):
    print(f"⬇️ Model not found locally, downloading to {model_path}...")
    from ultralytics.utils.downloads import attempt_download_asset
    url = f"https://github.com/ultralytics/assets/releases/download/v0.0.0/{model_name}"
    model_path = attempt_download_asset(url, model_path)
    print("✅ Download complete.")

model = YOLO(model_path)
print(f"✅ Loaded YOLO pose model from {model_path}")

# ==============================
# Step 4: Train
#   - Tune epochs/batch/imgsz/workers as needed
# ==============================
print("🚀 Starting YOLO pose fine-tuning...")
results = model.train(
    data=data_yaml_path,
    epochs=50,
    imgsz=640,
    batch=8,
    workers=4,
    name="part2",                              # run name
    project="/home/student/SYSY/yolo_runs",    # output dir
    save=True
)
