
This repository contains the code and instructions for a 3-phase project that builds a 2D pose estimation pipeline for surgical instruments using synthetic data, training, and unsupervised refinement on real (unlabeled) surgical videos.

Contents:

* Phase 1 — Synthetic Data Generation
* Phase 2 — 2D Pose Estimation (training on synthetic data)
* Phase 3 — Model Refinement (pseudo-labeling on real data)
* Reproducibility steps (commands & scripts)
* Environment & dependencies
* Dataset statistics & implemented variations
* Downloads (trained weights)
* Troubleshooting & contact

<img width="512" height="512" alt="Chicks_with_Tools" src="https://github.com/user-attachments/assets/88c917eb-3e79-44b0-aa08-cd5e9d8b61c2" />

---

# Environment & installation

## Python environment

Create a virtual environment (venv or conda) and install core Python packages:

```bash
# using venv
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Phase 1 — Synthetic Data Generation

## Summary

We generate synthetic images (in our runs: 8,000 images, 80/20 train/val split) of surgical instruments (needle holders and tweezers) using BlenderProc. Each rendered image comes with:

* RGB image (.jpg)
* RGB image with visualized keypoints (.jpg)
* hdf5 file (render outputs)
* YOLO-format pose keypoints file (.txt)

Keypoint scheme per instrument: **5 keypoints** — (p1, p2) two extremes along main axis; (p3) lateral extreme; and two cluster centers (k=2). Bounding boxes are also exported in normalized YOLO format.

## Run the generator

From a machine with BlenderProc installed:

```bash
# run BlenderProc script: change -n to desired #images
blenderproc run synthetic_data_generator.py -- -n 8000
```

Script: `synthetic_data_generator.py` — main steps

* Loads .obj models from `resources_dir` (surgical tools).
* Randomizes instrument pose, materials, lighting, HDRI backgrounds.
* Adds random primitive objects to create clutter / occlusions.
* Renders to hdf5 format.
* Converts HDF5 -> images and generates pose keypoint annotations.

## Data output layout (example)

```
output/
  hdf5_format/
    0.hdf5
    1.hdf5
    ...
  jpg_format/
    0_color.jpg
    0_pose_keypoints.jpg
    0_pose_keypoints.txt
    ...
  train/
    images/
    labels/
  val/
    images/
    labels/
```

---

# Dataset statistics & implemented variations

* Total images generated: **8,000** (80% train, 20% val)
* Image resolution: defined in `camera.json` (e.g. 512×512)
* Instruments per image: 10% single tweezer, 10% single needle-holder, 80% both
* Keypoints per instrument: **5**
* Outputs per sample: RGB image, visualized image, hdf5, pose keypoints txt

### Implemented variations

* **Instrument pose**: random location, rotation, scale

  * Location: `[-2, 2]` (x,y,z)
  * Rotation: `[0, 2π]` (all axes)
  * Scale: `[0.5, 1.5]`
* **Lighting**: randomized (POINT, SUN, SPOT, AREA), energy \~200–1000, color RGB in \[0.5–1.0]
* **Backgrounds**: HDRIs (Polyhaven-style) randomly sampled
* **Additional objects**: 3–5 primitives (sphere, cone, cylinder, cube, plane, monkey) — simulate clutter
* **Render noise**: denoiser disabled and lowered sample count to simulate motion/blur artifacts

---

# 2D Pose Ground Truth Automation

For each instrument mask:

1. Compute two furthest points `(p1, p2)` via pairwise distance matrix — these approximate instrument endpoints / main axis.
2. Compute a perpendicular vector to the main axis; project contour points onto it and pick a lateral extreme `(p3)`.
3. Run KMeans (k=2) on contour points and use cluster centers as two internal reference points.
4. Save five keypoints in YOLO keypoint format together with normalized bounding-box coordinates.

This geometric approach avoids manual annotation and produces stable, repeatable keypoints for a wide range of orientations.

---

# Phase 2 — Training 2D Pose Estimator on Synthetic Data

## Model architecture

We fine-tuned an Ultralytics YOLO pose model (pose-capable variant). This family provides object-level keypoint estimation with high efficiency and built-in augmentation.


# Phase 3 — Model Refinement (Pseudo-labeling on real, unlabeled data)

## Strategy

1. Run Phase 2 model on unlabeled surgical videos/frames.
2. Keep high-confidence predictions only (confidence ≥ 0.8). Save detections every `N` frames (we used N=5) to reduce redundancy.
3. Convert predictions to YOLO keypoint label files and merge into training set (after deduplication).
4. Retrain model with combined dataset for 20 epochs. Repeat pseudo-labeling & retraining for 2–3 rounds.

# Results after refinement

* Observed qualitative and quantitative improvements in robustness to occlusions and complex backgrounds.
* Measured gains on pose metrics: increases in mAP\@50(P) and mAP\@50–95(P), and improved precision/recall curves after refinement.
* Remaining failure modes: some misclassifications, missed detections under heavy occlusion, and occasional inaccurate keypoints.

# Downloads (final model weights & videos)
All final trained model weights (both synthetic-only from Phase 2 and refined from Phase 3), as well as example inference videos from each phase, can be downloaded from the following Google Drive folder:

🔗 [Google Drive – Models & Videos](https://drive.google.com/drive/folders/19jxiG_7TiTLIPjc_LbhHRyZUBR4CW0Zd?usp=sharing)

---


# Authors

For questions about the code or reproducing the experiments:


* Shani Angel
* Yonathan Haber-Afek
