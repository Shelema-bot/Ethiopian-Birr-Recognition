"""
train_yolo.py
=============
Train YOLOv8-nano on the prepared Ethiopian Birr detection dataset.

Model   : YOLOv8n (nano) — smallest, fastest, CPU-trainable
Epochs  : 50 (early-stopping patience 10)
imgsz   : 224  (matches source image size exactly)
Batch   : 16
Device  : cpu

Output:
    models/yolo_birr/          <- training run folder
    models/yolo_birr/weights/best.pt   <- best checkpoint (use this)
    models/yolo_birr/weights/last.pt   <- last epoch

Run from project root:
    python src/train_yolo.py
Training on CPU takes ~3-6 hours for 50 epochs.
You can interrupt (Ctrl+C) and resume; best.pt is saved every time val mAP improves.
"""

import os, pathlib, sys
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

ROOT      = pathlib.Path(".")
DATA_YAML = ROOT / "dataset" / "detection" / "data.yaml"
OUT_DIR   = ROOT / "models" / "yolo_birr"

if not DATA_YAML.exists():
    sys.exit(f"ERROR: {DATA_YAML} not found. Run src/prepare_detection_data.py first.")

print("=" * 60)
print("Phase 2 — YOLOv8-nano Training")
print(f"Data   : {DATA_YAML}")
print(f"Output : {OUT_DIR}")
print("=" * 60)

from ultralytics import YOLO

model = YOLO("yolov8n.pt")   # downloads ~6 MB on first run

results = model.train(
    data      = str(DATA_YAML),
    epochs    = 50,
    imgsz     = 224,
    batch     = 16,
    device    = "cpu",
    project   = str(ROOT / "models"),
    name      = "yolo_birr",
    exist_ok  = True,          # resume / overwrite existing run
    patience  = 10,            # early stopping
    workers   = 0,             # 0 = main process only (safe on Windows)
    verbose   = True,
    plots     = True,
    save      = True,
    save_period = 10,          # also save every 10 epochs
)

print("\n" + "=" * 60)
print("Training complete.")
best = ROOT / "models" / "yolo_birr" / "weights" / "best.pt"
print(f"Best model : {best}")
print(f"mAP50      : {results.results_dict.get('metrics/mAP50(B)', 'N/A'):.4f}")
print(f"mAP50-95   : {results.results_dict.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
print("=" * 60)
