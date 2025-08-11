import pandas as pd
import matplotlib.pyplot as plt
import os

# === Path to results.csv ===
results_csv = "/home/student/SYSY/yolo_runs/part22/results.csv"  # Our result path

assert os.path.exists(results_csv), f"❌ results.csv not found at: {results_csv}"

# === Load data ===
df = pd.read_csv(results_csv)

# === Create output folder for graphs ===
output_dir = os.path.join(os.path.dirname(results_csv), "graphs")
os.makedirs(output_dir, exist_ok=True)

# === Define loss columns (train/val pairs) ===
loss_pairs = [
    ("train/box_loss", "val/box_loss"),
    ("train/pose_loss", "val/pose_loss"),
    ("train/kobj_loss", "val/kobj_loss"),
    ("train/cls_loss", "val/cls_loss"),
    ("train/dfl_loss", "val/dfl_loss")
]

# === Plot losses ===
for train_col, val_col in loss_pairs:
    if train_col in df.columns and val_col in df.columns:
        plt.figure(figsize=(8, 5))
        plt.plot(df['epoch'], df[train_col], label=f"{train_col}", marker='o')
        plt.plot(df['epoch'], df[val_col], label=f"{val_col}", marker='o')
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title(f"{train_col} vs {val_col}")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, f"{train_col.replace('/', '_')}_vs_val.png"))
        plt.close()

# === Plot other columns individually ===
exclude_cols = ['epoch'] + [c for pair in loss_pairs for c in pair]
for col in df.columns:
    if col not in exclude_cols:
        plt.figure(figsize=(8, 5))
        plt.plot(df['epoch'], df[col], marker='o')
        plt.xlabel("Epoch")
        plt.ylabel(col)
        plt.title(col)
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, f"{col.replace('/', '_')}.png"))
        plt.close()

# === Grouped metrics plot ===
metric_cols = [c for c in df.columns if 'metrics/' in c]
if metric_cols:
    plt.figure(figsize=(10, 6))
    for col in metric_cols:
        plt.plot(df['epoch'], df[col], label=col, marker='o')
    plt.xlabel("Epoch")
    plt.ylabel("Metrics value")
    plt.title("Metrics comparison")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "metrics_grouped.png"))
    plt.close()

# === Grouped learning rates plot ===
lr_cols = [c for c in df.columns if 'lr/' in c]
if lr_cols:
    plt.figure(figsize=(10, 6))
    for col in lr_cols:
        plt.plot(df['epoch'], df[col], label=col, marker='o')
    plt.xlabel("Epoch")
    plt.ylabel("Learning rate")
    plt.title("Learning rates over epochs")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "learning_rates_grouped.png"))
    plt.close()

print(f"✅ All graphs saved in: {output_dir}")
