# AI-Based Ethiopian Birr Recognition System

An AI-powered Streamlit application that recognises Ethiopian Birr banknote
denominations (5, 10, 50, 100, 200 Birr) from uploaded photos or live webcam
captures, with experimental presence detection to reject non-note images.

---

## Quick start

### Desktop app (native window — recommended)
```powershell
cd "c:\Users\negie\OneDrive\Desktop\Birr_Recognition_Project"
.\run
```
Or directly:
```powershell
venv\Scripts\python.exe desktop_app.py
```

### Web app (Streamlit in Chrome)
```powershell
venv\Scripts\streamlit.exe run app.py
```

Then open **http://localhost:8501** in Chrome (web app only).

---

## Features

| Feature | Detail |
|---------|--------|
| Denomination recognition | 5 · 10 · 50 · 100 · 200 Birr via MobileNetV2 |
| Test accuracy (single note) | 87.53 % on 770 held-out images |
| Multi-note detection | YOLOv8-nano (mAP50 = 0.967) — detects multiple notes in one image |
| Bounding boxes | Colour-coded boxes drawn per denomination |
| Note counting | Count per denomination + total notes + total amount |
| **Desktop app** | PySide6 native Qt6 — Sidebar, Dashboard, Recognition, History |
| **Recognition History** | Stores sessions (timestamp, source, counts, total) persistently |
| **Launcher** | `.\run` — single command launch from PowerShell |
| Presence detection | Experimental Mahalanobis OOD check |
| Camera capture | OpenCV (desktop) |
| File upload | JPG / JPEG / PNG / BMP / TIFF, single or multiple images |
| Voice output | gTTS — announces denominations and total amount |
| Authenticity screening | Architecture in place; needs counterfeit training data |

---

## Project structure

```
Birr_Recognition_Project/
│
├── app.py                          # Streamlit application (main entry point)
├── requirements.txt                # Python dependencies
├── dataset_sample_grid.png         # Sample grid image for documentation
│
├── src/                            # Source modules
│   │
│   ├── — Runtime (used by app.py) —
│   ├── predict.py                  # Load model, preprocess, run inference
│   ├── presence.py                 # Two-stage OOD + denomination pipeline
│   ├── authenticity.py             # Counterfeit screening contract (not yet active)
│   │
│   ├── — Tests —
│   ├── test_five_class.py          # 28 static tests (model, pipeline, app)
│   ├── test_app_runtime.py         # Streamlit AppTest boot smoke test
│   ├── test_camera_flow.py         # Simulated camera capture end-to-end
│   ├── test_presence.py            # 8 required presence-detection test cases
│   │
│   └── — Build / training tools —
│       ├── build_presence_stats.py # Build Mahalanobis OOD stats → models/presence_stats.npz
│       ├── add_five_birr.py        # Extract 5 Birr crops from annotation ZIPs
│       ├── extract_dataset.py      # General annotation-ZIP extraction
│       ├── split_dataset.py        # Group-aware 70/15/15 train/val/test split
│       ├── prepare_images.py       # Resize + white-canvas preprocessing
│       ├── train_model.py          # Stage 1: train frozen MobileNetV2 (4-class)
│       ├── train_five_class.py     # Stage 1: train frozen MobileNetV2 (5-class)
│       ├── fine_tune.py            # Stage 2: unfreeze last 30 layers (4-class)
│       └── fine_tune_five_class.py # Stage 2: unfreeze last 30 layers (5-class)
│
├── models/
│   ├── birr_five_class_ft_best.keras  # ★ ACTIVE — 5-class fine-tuned (87.01 %)
│   ├── presence_stats.npz             # ★ ACTIVE — Mahalanobis OOD threshold/stats
│   ├── birr_five_class_best.keras     # Stage-1 five-class checkpoint (82.42 %)
│   ├── birr_finetuned_best.keras      # Stage-2 four-class checkpoint (86.62 %)
│   └── birr_best.keras                # Original four-class baseline (86.95 %)
│
├── dataset/
│   ├── raw/                        # Original annotated crops (5 / 10 / 50 / 100 / 200)
│   │   ├── 5/   (1 045 images)
│   │   ├── 10/  (1 004 images)
│   │   ├── 50/  (1 029 images)
│   │   ├── 100/ (1 008 images)
│   │   └── 200/ (1 041 images)
│   │
│   └── ready/                      # Preprocessed 224×224 white-canvas images
│       ├── train/      (3 589 images — 5 classes)
│       ├── validation/ (  768 images — 5 classes)
│       └── test/       (  770 images — 5 classes)
│
└── docs/                           # Development reports
    ├── FIVE_CLASS_REPORT.md
    ├── IMPROVEMENT_REPORT.md
    ├── COUNTERFEIT_SCREENING_REPORT.md
    ├── CAMERA_FIX_REPORT.md
    └── PRESENCE_DETECTION_REPORT.md
```

---

## Running the tests

```powershell
# Static checks (model, pipeline, disclaimer, authenticity)
venv\Scripts\python.exe src\test_five_class.py

# App boot smoke test
venv\Scripts\python.exe src\test_app_runtime.py

# Simulated camera capture end-to-end
venv\Scripts\python.exe src\test_camera_flow.py

# Two-stage presence detection (8 required test cases)
venv\Scripts\python.exe src\test_presence.py
```

---

## Presence detection — known limitations

The Stage-1 OOD mechanism uses Mahalanobis distance on 1280-d MobileNetV2
features and was calibrated on note crops only. It has **not** been tested
on real-world "no-note" photographs.

| Synthetic input | Behaviour |
|----------------|-----------|
| Grey / dark / coloured fills | Correctly rejected |
| Random noise | Correctly rejected |
| **White / near-white backgrounds** | **May NOT be rejected** (blind spot — training images use white padding) |

To build a reliable Stage 1, collect full-scene photos (notes held in hand,
empty tables, ordinary objects) and train a dedicated binary classifier.

---

## Rebuilding the OOD statistics

If the model is retrained, regenerate `models/presence_stats.npz`:

```powershell
venv\Scripts\python.exe src\build_presence_stats.py
```

The script caches train features to `models/presence_train_cache.npz` on the
first run (takes ~2 min on CPU). Subsequent runs reuse the cache and finish in
under a minute.

---

## Install dependencies

```powershell
venv\Scripts\pip.exe install -r requirements.txt
```

Requires Python 3.11, TensorFlow 2.22, Streamlit 1.67. See `requirements.txt`
for full pinned versions.

---

## Disclaimer

This system provides **experimental AI-based currency screening only**.
It does not officially authenticate Ethiopian Birr. Results may be incorrect.
If a note is suspected to be counterfeit, seek verification from an authorized
financial institution.
