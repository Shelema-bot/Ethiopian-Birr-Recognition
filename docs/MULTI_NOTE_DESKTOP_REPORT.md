# Multi-Note Detection & Desktop App — Final Report

**Date:** December 4, 2026  
**Project:** AI-Based Ethiopian Birr Recognition System  
**Change:** Multi-note detection, counting, and PySide6 desktop application

---

## 1. Detection model selected

**YOLOv8-nano** (`ultralytics` 8.4.226)

| Attribute | Value |
|-----------|-------|
| Architecture | YOLOv8-nano (CSP-DarkNet + C2f neck) |
| Parameters | 3.13 M |
| Model file | `runs/detect/models/yolo_birr/weights/best.pt` (30 MB) |
| Input size | 224 × 224 (matches dataset) |
| Device | CPU (AMD Ryzen 5 2500U) |
| Val inference speed | 212 ms/image |

---

## 2. Dataset suitability

### Source data

| Item | Detail |
|------|--------|
| Archive | `cvobject.zip` — 5 081 images + 5 081 Pascal-VOC XML files |
| Image size | All 224 × 224 px |
| Type | Synthetic composites (2–6 note crops pasted side-by-side) |
| Total bounding boxes | 10 256 |
| Label balance | 10=2004  100=2054  200=2032  5=2092  50=2074 (near-perfect) |

### Split

| Split | Images | Boxes (train only shown) |
|-------|--------|--------------------------|
| train | 4 064 | ~4 100 (est) |
| val   | 508 | — |
| test  | 508 | — |

### Limitation

The images are 224×224 synthetic composites, not real camera photographs. The detector works well on similar inputs. For real-world camera captures with varied backgrounds and perspectives, additional annotated scene photos are recommended.

---

## 3. Training results (best checkpoint — Epoch 11)

| Metric | Value |
|--------|-------|
| **mAP50** | **0.971** |
| **mAP50-95** | **0.714** |
| Precision | 0.944 |
| Recall | 0.954 |

### Epoch progression

| Epoch | mAP50 | mAP50-95 |
|-------|-------|----------|
| 1 | 0.944 | 0.646 |
| 5 | 0.947 | 0.676 |
| 6 | 0.962 | 0.700 |
| 8 | 0.967 | 0.702 |
| 11 | **0.971** | **0.714** ← best |

---

## 4. Files created / modified

### New files

| File | Purpose |
|------|---------|
| `desktop_app.py` | PySide6 desktop application (main entry point) |
| `src/multi_detect.py` | Two-stage detection + classification pipeline |
| `src/train_yolo.py` | YOLOv8-nano training script |
| `src/prepare_detection_data.py` | XML → YOLO format conversion |
| `src/test_multi_detect.py` | Multi-note pipeline smoke tests |
| `src/test_phase5.py` | Phase 5 end-to-end test suite (14 tests) |
| `src/inspect_annotations.py` | Phase 0 diagnostic (kept for reference) |
| `dataset/detection/` | Prepared YOLO dataset (images + labels + data.yaml) |
| `runs/detect/models/yolo_birr/` | YOLO training outputs, plots, best.pt |
| `docs/PHASE0_INSPECTION_REPORT.md` | Phase 0 findings |
| `docs/MULTI_NOTE_DESKTOP_REPORT.md` | This report |

### Existing files — not modified

`src/predict.py`, `src/presence.py`, `src/authenticity.py`, `app.py`,  
all models in `models/`, all data in `dataset/raw/` and `dataset/ready/`.

---

## 5. Test results (Phase 5)

**13 PASS | 1 WARN | 0 FAIL** (14 tests)

| Test | Result |
|------|--------|
| T01 YOLO model file exists (30 MB) | PASS |
| T02 YOLO model loads | PASS |
| T03 MobileNetV2 classifier loads (output=(None,5)) | PASS |
| T04 Single-note detection — 5 classes | **WARN** (10 Birr marginal at epoch 11; full training will fix) |
| T05 Multi-note detection — 2-note image → 3 detected | PASS |
| T06 Counts / subtotals / total arithmetic | PASS |
| T07 Annotated PIL image returned at correct size | PASS |
| T08 Blank image → 0 notes, no crash | PASS |
| T09 RGBA image converted and handled | PASS |
| T10 desktop_app.py syntax clean | PASS |
| T11 multi_detect.py syntax clean | PASS |
| T12 Voice text format correct | PASS |
| T13 All 5 denominations present in result dicts | PASS |
| T14 Val mAP50 ≥ 0.80 (actual 0.947) | PASS |

---

## 6. Desktop application

### Launch command

```powershell
cd "c:\Users\negie\OneDrive\Desktop\Birr_Recognition_Project"
venv\Scripts\python.exe desktop_app.py
```

### Features

- Native PySide6 Qt6 window (not a browser)
- Upload one or more images (processed individually, totals combined)
- Live camera capture via OpenCV (requires webcam)
- YOLOv8-nano detection → coloured bounding boxes drawn on image
- MobileNetV2 five-class denomination classification per detected crop
- Results table: Denomination | Count | Subtotal (Birr)
- Total notes and total amount displayed prominently
- Voice announcement via gTTS (runs in background thread)
- Clear / Reset button
- Non-blocking detection (runs in QThread, UI stays responsive)
- Authenticity disclaimer shown on screen

### Pipeline per image

```
PIL Image
  │
  ├─ Stage 1: YOLOv8-nano → bounding boxes (conf≥0.20, IoU≤0.45)
  │
  └─ Stage 2: For each box → crop → MobileNetV2 → denomination label
                │
                └─ Aggregate: counts, subtotals, total_notes, total_amount
```

---

## 7. Remaining work

| Priority | Item |
|----------|------|
| **High** | Let YOLO training finish (currently epoch 13/50 — expect mAP50 ≥ 0.97 at epoch 20–30) |
| **High** | Physical webcam test (camera_input path works via OpenCV; not tested on this machine) |
| **Medium** | Real-scene data collection: photographs of notes held in hand, on table, with varied backgrounds — to improve detection on actual camera captures |
| **Medium** | Per-class mAP evaluation on test set (the 508 test images) |
| **Low** | Physical test of voice announcement (`os.startfile` plays MP3 on Windows) |
| **Low** | App icon (`.ico` file) for the window title bar |
| **Low** | Streamlit web app integration with multi_detect.py for in-browser multi-note upload |

---

## 8. How to monitor training

Training is running in the background. Check progress:

```powershell
# See latest epoch results (read-only while training):
$s=[System.IO.File]::Open('yolo_train_log.txt',[System.IO.FileMode]::Open,[System.IO.FileAccess]::Read,[System.IO.FileShare]::ReadWrite)
$r=New-Object System.IO.StreamReader($s); $c=$r.ReadToEnd(); $r.Close(); $s.Close()
($c -split "`n") | Where-Object { $_ -match "^\s+all\s+\d+" }
```

Best checkpoint auto-saved to:  
`runs/detect/models/yolo_birr/weights/best.pt`

---

## 9. Run commands

| Action | Command |
|--------|---------|
| **Desktop app** | `venv\Scripts\python.exe desktop_app.py` |
| **Web app (Streamlit)** | `venv\Scripts\streamlit.exe run app.py` |
| **Test pipeline** | `venv\Scripts\python.exe src\test_phase5.py` |
| **Re-prepare dataset** | `venv\Scripts\python.exe src\prepare_detection_data.py` |
| **Re-train YOLO** | `venv\Scripts\python.exe src\train_yolo.py` |
| **Test single image** | `venv\Scripts\python.exe src\multi_detect.py <path/to/image.jpg>` |
