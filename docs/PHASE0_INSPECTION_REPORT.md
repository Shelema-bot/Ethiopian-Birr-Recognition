# Phase 0 Inspection Report

**Date:** December 4, 2026  
**Project:** AI-Based Ethiopian Birr Recognition System  
**Purpose:** Establish facts before implementing multiple-note detection, counting, and desktop UI

---

## 1. What exists in the project today

| Item | Detail |
|------|--------|
| Active model | `birr_five_class_ft_best.keras` — MobileNetV2, 87.53 % test accuracy |
| Classes | 5, 10, 50, 100, 200 Birr (neuron order: 5→0, 10→1, 50→2, 100→3, 200→4) |
| Raw images | 5 133 note crops across 5 class folders (`dataset/raw/`) |
| Preprocessed images | 5 127 × 224×224 white-canvas images (`dataset/ready/`) |
| Splits | train 3 589 · val 768 · test 770 |
| Other models | `birr_best.keras` (4-class), `birr_finetuned_best.keras`, `birr_five_class_best.keras` — all preserved |

---

## 2. What the annotations actually contain

### Archive summary

| Archive | XML files | JPEG files | Notes |
|---------|-----------|------------|-------|
| `CV.zip` | 5 081 | 0 | Annotations only |
| `cvobject.zip` | 5 081 | 5 081 | Annotations **and** source images |

### Bounding-box findings

| Metric | Value |
|--------|-------|
| Total XMLs parsed | 10 162 (5 081 unique source files × 2 archives) |
| Unique source images | 5 081 |
| Source images with **1 note** | **0** |
| Source images with **2+ notes** | **5 081** (100 %) |
| Distribution | 2 notes: 5 039 · 4 notes: 37 · 6 notes: 5 |
| Total bounding-box annotations | **10 256** |
| Label distribution | 5→2092 · 50→2074 · 100→2054 · 200→2032 · 10→2004 |
| Box width range | 24 – 218 px (median 125 px) |
| Box height range | 26 – 219 px (median 160 px) |
| Box W / image W | 0.11 – 0.97 (median 0.56) |

### Critical finding — image size

**All 5 081 source images are 224 × 224 pixels.** This is the same resolution as the preprocessed training crops, not the size of a real camera photograph (typically 1920 × 1080 or larger). The "source scenes" in the archive are small composite images, each showing 2–6 note crops pasted together on a plain background. They are not real photographs of notes being held or placed on a table.

**What this means for detection:**

- ✅ Each image has correct Pascal-VOC XML annotations with valid bounding boxes, label names, and image dimensions.
- ✅ 5 081 annotated multi-note images are available — enough to train a detection model.
- ⚠️ The images are synthetic composites at 224 × 224, not real-scene photographs. A detector trained on them will perform best on similar images and may generalise less well to real camera captures with varied backgrounds, lighting, and perspective.
- ⚠️ For production-quality detection from a camera, additional real-scene images with annotations would be needed.

---

## 3. Hardware and package inventory

### Hardware

| Item | Value |
|------|-------|
| OS | Windows 10 (10.0.19045) |
| Python | 3.11.9 |
| TensorFlow | 2.22.0 |
| GPU | **None** — TF ≥ 2.11 on native Windows does not support CUDA |
| Inference mode | CPU only |

### Packages already installed in venv

| Package | Version | Needed for |
|---------|---------|-----------|
| tensorflow | 2.22.0 | Model inference |
| keras | 3.15.1 | Model loading |
| opencv-python | 5.1.0.95 | Image processing, drawing boxes |
| numpy | 2.4.6 | Array operations |
| Pillow | 13.0.0 | Image loading |
| scikit-learn | 1.9.1 | Evaluation metrics |
| matplotlib | 3.11.2 | Plotting |
| streamlit | 1.67.0 | Current web UI |
| gTTS | 2.5.4 | Voice output |

### Packages **not** installed

| Package | Needed for | Install cost |
|---------|-----------|--------------|
| `ultralytics` | YOLOv8 detection | `pip install ultralytics` (~50 MB) |
| `PySide6` | Qt6 desktop GUI | `pip install PySide6` (~150 MB) |
| `customtkinter` | Modern tkinter GUI | `pip install customtkinter` (~2 MB) |
| `torch` / `torchvision` | YOLOv8 backbone | `pip install torch torchvision` (~2 GB CPU) |

---

## 4. Can we train an object detector?

### Short answer: Yes, with the data available — but with the caveats above.

The 5 081 annotated 224 × 224 images with 10 256 bounding boxes are sufficient to train a small detector. The recommended approach is **YOLOv8-nano** (`yolov8n`), which:

- Runs on CPU (no GPU required) in ~200 ms per frame
- Has a ~6 MB weight file
- Accepts Pascal-VOC XML directly after conversion to YOLO label format
- Achieves usable mAP on small datasets (500+ images per class)
- Is installable via `pip install ultralytics` without compiling anything

Training on CPU for 50–100 epochs on 4 000 images (~80 % of 5 081) will take approximately 4–8 hours. The result will be a detector that works on 224 × 224 composite images reliably and on real photos with moderate confidence.

**Alternative considered — TensorFlow Object Detection API:** Heavier, requires separate installation, slower to train, harder to deploy. Not recommended given CPU-only hardware.

**Alternative considered — OpenCV sliding-window:** Can locate notes in an image by running the existing classifier across crops, but is very slow (~30 s per image on CPU), inaccurate at localisation, and not recommended.

---

## 5. Desktop application recommendation

### Recommendation: PySide6 (Qt6)

| Option | Verdict | Reason |
|--------|---------|--------|
| **PySide6** | ✅ Recommended | Native Qt6 window, modern look, camera via `QCamera`, tables, layouts, threads for non-blocking inference |
| tkinter + customtkinter | ⚠️ Acceptable | Already installed (stdlib), modern with customtkinter, but less powerful for camera and threading |
| Streamlit embedded in Electron/CEF | ❌ Rejected | Still a browser — does not meet the "own window" requirement |
| PyQt6 | ⚠️ Same as PySide6 but commercial license for some uses | PySide6 is the official Qt Python binding with LGPL |

PySide6 must be installed (`pip install PySide6`). It is compatible with TensorFlow 2.22 and Python 3.11.

---

## 6. Proposed architecture

```
desktop_app.py                    ← NEW main entry point (PySide6)
  │
  ├── MainWindow (QMainWindow)
  │     ├── ImagePanel             upload + camera preview
  │     ├── ResultTable            denomination × count × subtotal
  │     ├── TotalBar               total notes + total amount
  │     └── VoiceButton            gTTS announcement
  │
  └── WorkerThread (QThread)       runs inference off the UI thread
        ├── src/multi_detect.py   ← NEW two-stage pipeline
        │     ├── Stage 1: YOLOv8 detector → bounding boxes
        │     └── Stage 2: MobileNetV2 classifier → denomination per crop
        └── src/predict.py        ← EXISTING (unchanged)
```

The desktop app is a **separate entry point** from `app.py`. It reuses `src/predict.py` and the existing model directly. Streamlit and the existing web app remain fully functional alongside it.

---

## 7. Files to be created / modified

### New files

| File | Purpose |
|------|---------|
| `src/prepare_detection_data.py` | Extract CVobject.zip, convert Pascal-VOC XML → YOLO label format, split 80/20 |
| `src/train_yolo.py` | Train YOLOv8-nano on the prepared detection dataset |
| `src/multi_detect.py` | Two-stage inference: YOLO detect → MobileNetV2 classify each crop |
| `desktop_app.py` | PySide6 main window |
| `requirements_desktop.txt` | Additional dependencies (ultralytics, PySide6) |
| `docs/PHASE1_DETECTION_REPORT.md` | Evaluation after training |

### Existing files — not modified

| File | Status |
|------|--------|
| `src/predict.py` | Unchanged — reused by desktop app |
| `src/presence.py` | Unchanged |
| `app.py` | Unchanged — Streamlit web app still works |
| `models/birr_*.keras` | All preserved |
| `dataset/` | All preserved |

---

## 8. Implementation phases

| Phase | Description | Prerequisite |
|-------|-------------|-------------|
| **Phase 1** | Install packages, prepare detection data (XML → YOLO format), verify dataset | This report |
| **Phase 2** | Train YOLOv8-nano, evaluate mAP on held-out test set | Phase 1 complete |
| **Phase 3** | Write `src/multi_detect.py` — YOLO + classifier pipeline, test on sample images | Phase 2 model saved |
| **Phase 4** | Build PySide6 desktop app, wire up upload, camera, results table, voice | Phase 3 working |
| **Phase 5** | End-to-end test, write final report | Phase 4 complete |

---

## 9. What cannot be claimed yet

- Detection accuracy on real photographs (detector not trained yet)
- Camera behaviour on this specific hardware (physical test required)
- Multi-note counting accuracy on real photos (synthetic training data only)
- Performance on notes from different angles, lighting, or partial occlusion

None of these will be claimed until the relevant phase has been completed and evaluated.

---

## Decision summary

| Question | Answer |
|----------|--------|
| Does annotation data exist for detection? | Yes — 5 081 images, 10 256 boxes |
| Are those images real photos? | No — 224×224 synthetic composites |
| Is GPU available? | No — CPU only |
| Recommended detector | YOLOv8-nano via `ultralytics` |
| Recommended desktop GUI | PySide6 |
| Is the existing classifier preserved? | Yes — untouched throughout all phases |
| Ready to begin Phase 1? | Yes — pending user confirmation |
