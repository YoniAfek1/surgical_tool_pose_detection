<p align="center">
  <img width="340" height="512" alt="img" src="https://github.com/user-attachments/assets/49a6bd29-c713-41dd-8933-36bec9099537" />
</p>

# 2D Pose Estimation for Surgical Instruments Using Synthetic Data and Domain Adaptation

This repo contains a 3‑phase pipeline to estimate **2D keypoints** on surgical instruments:
1) generate a labeled **synthetic** dataset with BlenderProc,  
2) **fine‑tune** a YOLO pose model on the synthetic set, and  
3) **refine** on real, unlabeled surgical video via **pseudo‑labeling**.

---

# Phase 1 — Synthetic Data Generation

We render scenes with *needle holders* and *tweezers* using BlenderProc and export RGB, HDF5, YOLO‑format keypoints, and a visualization image.
You can find examples of the images with keypoints overlaid in the Synthetic images with ground truth labels folder.
---

# Dataset statistics & implemented variations

* Total images generated: **8,000** (80% train, 20% val)
* Instruments per image: 10% single tweezer, 10% single needle-holder, 80% both
* Keypoints per instrument: **5**
* Outputs per sample: RGB image, visualized image, hdf5, pose keypoints txt

### Implemented variations

* **Instrument pose**: random location, rotation, scale
  * Location: `[-2, 2]` (all axes)
  * Rotation: `[0, 2π]` (all axes)
  * Scale: `[0.5, 1.5]`
* **Lighting**: randomized (POINT, SUN, SPOT, AREA), energy \~200–1000, color RGB in \[0.5–1.0]
* **Backgrounds**: HDRIs (Polyhaven-style) randomly sampled
* **Additional objects**: 3–5 primitives (sphere, cone, cylinder, cube, plane, monkey) — simulate clutter
* **Render noise**: denoiser disabled and lowered sample count to simulate motion/blur artifacts

---

# 2D Pose Ground Truth Automation

<p align="center">
  <img width="512" height="512" alt="Synthetic_img" src="https://github.com/user-attachments/assets/fdb68a3a-08f5-44c2-ac48-c69907a23ec2" />
</p>

For each instrument mask:

1. Compute two furthest points `(p1, p2)` via pairwise distance matrix — these approximate instrument endpoints / main axis.
2. Compute a perpendicular vector to the main axis; project contour points onto it and pick a lateral extreme `(p3)`.
3. Run KMeans (k=2) on contour points and use cluster centers as two internal reference points.
4. Save five keypoints in YOLO keypoint format together with normalized bounding-box coordinates.

This geometric approach avoids manual annotation and produces stable, repeatable keypoints for a wide range of orientations.

---

# Phase 2 — Training 2D Pose Estimator on Synthetic Data

### Model architecture

We fine-tuned an Ultralytics YOLO pose model (pose-capable variant). This family provides object-level keypoint estimation with high efficiency and built-in augmentation.


# Phase 3 — Model Refinement (Pseudo-labeling on real, unlabeled data)

### Strategy

1. Run Phase 2 model on unlabeled surgical videos/frames.
2. Keep high-confidence predictions only (confidence ≥ 0.8). Save detections every `N` frames (we used N=5) to reduce redundancy.
3. Convert predictions to YOLO keypoint label files and merge into training set (after deduplication).
4. Retrain model with combined dataset for 20 epochs. Repeat pseudo-labeling & retraining for 3 rounds.

# Results after refinement

* Observed qualitative and quantitative improvements in robustness to occlusions and complex backgrounds.
* Measured gains on pose metrics: increases in mAP\@50(P) and mAP\@50–95(P), and improved precision/recall curves after refinement.
* Remaining failures: some misclassifications, missed detections under heavy occlusion, and occasional inaccurate keypoints.


# Environment & installation

### Python environment

Create a virtual environment (venv or conda) and install core Python packages:

```bash
# using venv
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

## Run the synthetic data generator
```bash
# run BlenderProc script: change -n to desired #images
blenderproc run synthetic_data_generator.py
```

## Downloads (final model weights & videos)
All final trained model weights (both synthetic-only from Phase 2 and refined from Phase 3), as well as example inference videos from each phase, can be downloaded from the following Google Drive folder:

🔗 [Google Drive – Models & Videos](https://drive.google.com/drive/folders/19jxiG_7TiTLIPjc_LbhHRyZUBR4CW0Zd?usp=sharing)

## Run Inference
Image:
1. Place the trained YOLO-Pose model and input image in the project folder.
2. Update paths in `predict.py`:
   ```python
   model_path = "model.pt"
   image_path = "image.png"
   output_image_path = "output.jpg"

3. Run the image prediction code 
  ```bash
  python predict.py
  ```
---

Video:
1. Place the trained YOLO-Pose model and input video in the project folder.
2. Update paths in `video.py`:
   ```python
   model_path = "model.pt"
   video_path = "video.mp4"
   output_video_path = "output.mp4"

3. Run the video prediction code 
  ```bash
  python video.py
  ```
---
