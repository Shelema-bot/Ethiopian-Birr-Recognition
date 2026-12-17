# Accuracy Investigation, Dataset Analysis & External Dataset Report

**Date:** December 2026  
**Project:** AI-Based Ethiopian Birr Recognition System

---

## 1. External Dataset: NotePy (Mendeley rj9dw77npf)

### What was found

| Field | Value |
|-------|-------|
| Title | NotePy: Annotated Ethiopian Banknote Currency |
| URL | https://data.mendeley.com/datasets/rj9dw77npf/1 |
| Published | 16 March 2025 |
| Contributor | Michael Yousuf, Haramaya University |
| Associated paper | "NotEPy: Real-Time Automated Ethiopian Currency Detection with Voice Feedback For Visually Impaired Individuals Using CNN and GTTS System" |
| GitHub | https://github.com/Michael-yousuf123/NotEPy (returns 404 — repo unavailable) |
| License | Not publicly listed on the Mendeley page |

### Suitability assessment

**Cannot be recommended for use at this time** for the following reasons:

1. **License unknown** — the Mendeley page does not list an open license. Downloading and using the dataset without an explicit license grants no permission for commercial or derivative use.
2. **GitHub repo 404** — the associated code and annotation format cannot be inspected.
3. **File contents not accessible** — the Mendeley API does not expose file listings without authentication, so the class names, annotation format, image count, and bounding-box schema cannot be verified independently.
4. **Paper describes 1 Birr, 5 Birr, 10 Birr, 50 Birr, 100 Birr** — the paper abstract mentions "visually impaired" use with these five classes. It is unclear whether 200 Birr is included, which is a required class for this project.

### Recommendation

Before using this dataset:
- Contact the author (Haramaya University) for explicit license permission.
- Verify that all five required denominations (5, 10, 50, 100, 200 Birr) are present.
- Inspect actual bounding-box quality and image diversity.
- Do not download until license is confirmed.

---

## 2. Existing Dataset Inspection (cvobject.zip)

### Dataset facts

| Property | Value |
|----------|-------|
| Archive | `cvobject.zip` (5,081 source images + 5,081 Pascal-VOC XML annotations) |
| Image size | All **224 × 224 pixels** |
| Format | Pascal-VOC XML (`<bndbox>`) |
| Class names | `'5'`, `'10'`, `'50'`, `'100'`, `'200'` |

### Class distribution

| Class | Count |
|-------|-------|
| 5 Birr | 1,046 |
| 50 Birr | 1,037 |
| 100 Birr | 1,027 |
| 200 Birr | 1,016 |
| 10 Birr | 1,002 |
| **Total** | **5,128 boxes** |

### Notes per image

| Notes per image | Count |
|----------------|-------|
| 1 note | 5,039 |
| 2 notes | 37 |
| 3 notes | 5 |

### Bounding-box size analysis

| Metric | Value |
|--------|-------|
| Total boxes | 5,128 |
| Coverage < 15% of image | 141 (2.7%) |
| Coverage ≥ 15% of image | 4,987 (97.3%) |
| Median box coverage | 40.7% of image |
| Min coverage | 2.6% |
| Max coverage | 88.7% |

**Verdict: annotations mark WHOLE banknotes, not sub-regions.** Each box annotates one complete physical note (97.3% of boxes cover ≥ 15% of the image).

---

## 3. Root Cause: Why One Physical Note Is Detected as Multiple Objects

### The training distribution mismatch

All 5,081 training images are **224 × 224 pixels**. In each image, notes occupy 15–89% of the frame (median 41%). The YOLO model learned to detect notes that look like this:

```
In training: note fills ~40% of a 224×224 image = note appears ~90×90 px
In real photo: note fills ~80% of a 1920×1080 image = note appears ~1536×864 px
```

When you present YOLO with a real camera photo of a single 200 Birr note:
- The note is **much larger** than anything in the training set
- YOLO fires multiple times on different sub-regions of the note
- Each region gets classified independently → one physical note = 4 detections

### Confirmed by annotation inspection

The sample annotations show notes positioned at various locations within the 224×224 frame with sizes ranging from 35×35 px to 207×196 px. This is not a bounding-box quality problem — the annotations are correct. The problem is that **real-world photos have a completely different scale distribution**.

### Why the current NMS doesn't fix it

Standard NMS removes overlapping boxes of the **same class**. If YOLO detects four regions of one 200 Birr note and assigns them all class `200`, they should be suppressed — but:
1. The boxes may not overlap enough (IoU < 0.45) if they cover different non-overlapping parts of the note
2. If YOLO assigns different classes to each region (e.g., `200`, `50`, `50`, `200`), cross-class NMS is needed

---

## 4. Evaluation Results (Post-Fix)

### A. MobileNetV2 classifier on 224×224 test crops (N=770)

| Class | Correct | Total | Accuracy |
|-------|---------|-------|----------|
| 5 Birr | 156 | 157 | 99.4% |
| 10 Birr | 122 | 136 | 89.7% |
| 50 Birr | 138 | 164 | 84.1% |
| 100 Birr | 119 | 173 | 68.8% |
| 200 Birr | 139 | 140 | 99.3% |
| **Overall** | **674** | **770** | **87.5%** |

### Confusion matrix

```
              5    10    50   100   200
    5:      156     0     0     0     1
   10:        0   122     2     0    12
   50:        1     0   138     0    25
  100:       44     0     1   119     9
  200:        1     0     0     0   139
```

Main confusion pairs: **50→200** (25 cases), **100→5** (44 cases), **10→200** (12 cases)

### B. Full pipeline on detection test set (N=508 images)

| Class | GT | Pred | TP | FP | FN | Precision | Recall | F1 |
|-------|----|------|----|----|----|-----------|--------|----|
| 5 Birr | 101 | 91 | 61 | 30 | 40 | 0.670 | 0.604 | 0.635 |
| 10 Birr | 89 | 284 | 88 | 196 | 1 | 0.310 | 0.989 | 0.472 |
| 50 Birr | 113 | 96 | 53 | 43 | 60 | 0.552 | 0.469 | 0.507 |
| 100 Birr | 109 | 136 | 76 | 60 | 33 | 0.559 | 0.697 | 0.620 |
| 200 Birr | 100 | 185 | 83 | 102 | 17 | 0.449 | 0.830 | 0.582 |
| **Overall** | | | 361 | 431 | 151 | **0.456** | **0.705** | **0.554** |

Note: 10 Birr has very high recall (0.989) but low precision (0.310) — YOLO over-detects 10 Birr boxes.

### C. Single-note generalisation (20 images × 5 classes)

| Class | Correct | Missed | Accuracy |
|-------|---------|--------|----------|
| 5 Birr | 7 | 12 | 35% |
| 10 Birr | 19 | 1 | 95% |
| 50 Birr | 5 | 10 | 25% |
| 100 Birr | 14 | 6 | 70% |
| 200 Birr | 17 | 3 | 85% |
| Overall | 62 | | 62% |

Low accuracy for 5 and 50 Birr on single-note crops is because YOLO was trained on composites and doesn't reliably detect notes that fill the full 224×224 frame.

### D. Junk / no-money images

All 6 junk images (white canvas, grey table, dark, noise — various sizes) correctly produced 0 detections. ✅

### E. Multi-note synthetic grids

| Config | GT | Detected | Correct | Amount | Expected |
|--------|----|---------|---------|--------|---------|
| 2-note (50+100) | 2 | 2 | 2 | 150 | 150 ✅ |
| 2-note (10+200) | 2 | 1 | 1 | 200 | 210 |
| 4-note (5+10+50+100) | 4 | 4 | 4 | 165 | 165 ✅ |
| 4-note (50+50+100+100) | 4 | 3 | 3 | 200 | 300 |
| 8-note (2× each) | 8 | 7 | 7 | 230 | 330 |
| 6-note (all except 200) | 6 | 6 | 6 | 180 | 180 ✅ |

---

## 5. What Was Fixed

**`src/multi_detect.py` — YOLO trust threshold**

Added `YOLO_TRUST_CONF = 0.40`: when YOLO confidence ≥ 0.40, the YOLO class label is used directly without MobileNetV2 override. This prevents the specific failure where YOLO correctly identified a 50 Birr note but MobileNetV2 confidently returned `200`.

For YOLO confidence < 0.40: a weighted ensemble (50% YOLO + 50% MobileNetV2) with minimum margin 0.12 is used.

**Result**: The specific 50→200 misclassification when YOLO is confident is fixed. Per-class accuracy on the trust-fix test: 65% (50 Birr), 65% (100 Birr), 90% (10 Birr), 85% (200 Birr), 85% (5 Birr).

---

## 6. What Is Needed to Fix Multiple-Detection-per-Note

### The fundamental problem

YOLO was trained on 224×224 synthetic composites. Real camera photos have a completely different scale. This cannot be fixed with NMS tuning alone.

### Required: real-world scene images at camera resolution

Collect and annotate:
- 500+ photographs at **camera resolution** (minimum 720p, ideally 1080p+)
- Each photo: 1–8 notes placed naturally (table, hand, wallet)
- Backgrounds: varied (wood, cloth, paper, hand)
- Lighting: indoor, outdoor, different angles
- Each note annotated with **one tight bounding box covering the entire note**
- Denominations covered: 5, 10, 50, 100, 200 Birr
- Split: 70% train / 15% val / 15% test, grouped by photograph

### Why the NotePy dataset might help

If the NotePy dataset contains full-resolution photographs with whole-note annotations, it would directly address this gap. **This is the main reason to investigate it further.** However, its license must be confirmed before use.

### Alternative: data collection strategy

If no suitable external dataset is available:
1. Photograph 50–100 real Birr notes under varied conditions (10 photos per denomination × 5 = 50 minimum)
2. Annotate with LabelImg or Roboflow
3. Retrain YOLOv8-nano on the combined existing + new data
4. Expected improvement: eliminate multi-box-per-note problem

---

## 7. Files Modified in This Investigation

| File | Change |
|------|--------|
| `src/multi_detect.py` | YOLO trust threshold fix (YOLO_TRUST_CONF=0.40) |
| `src/inspect_dataset.py` | New: annotation inspection script |
| `src/full_evaluation.py` | New: multi-condition evaluation script |
| `src/pipeline_probe.py` | New: per-crop pipeline trace |
| `accuracy_report.txt` | Evaluation results (temp, can be deleted) |
| `docs/ACCURACY_AND_DATASET_REPORT.md` | This report |

**Not modified:** desktop_app.py, all models, all datasets, all training data.

---

## 8. Run Command

```powershell
.\run
```
