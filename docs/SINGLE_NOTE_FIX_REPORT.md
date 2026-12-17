# Single-Note Multi-Detection Fix — Final Report

**Date:** December 2026  
**Problem:** One physical banknote was detected as multiple objects (e.g. 1 × 200 Birr note → 4 detections)  
**Fix:** Same-denomination fragment merging in `src/multi_detect.py`

---

## 1. Root Cause

The YOLO model was trained on **224×224 pixel composite images** where each note occupied 15–89% of the frame (median 41%). When a real camera photo shows a note **filling most of the frame**, each sub-region of the note (top-left, top-right, bottom-left, bottom-right) individually matches the training distribution of "a note at ~10% coverage". YOLO fires once per region, producing 3–4 detections of **different non-overlapping regions** of the same physical note.

**Confirmed by probe** (`twohundred_1002_object_1.jpg`):
```
4 boxes on ONE 200 Birr note:
  Box 1: [107,16,174,93]  67×77  area=10.3%  conf=0.69
  Box 2: [106,134,174,206] 68×72  area=9.8%  conf=0.38
  Box 3: [50,131,115,206]  65×75  area=9.7%  conf=0.38
  Box 4: [50,12,119,77]    69×65  area=8.9%  conf=0.30
  IoU between all pairs: 0.07–0.08  ← non-overlapping, NMS cannot remove them
```

Standard NMS cannot fix this because the boxes **do not overlap** — they cover different physical regions of the same note.

---

## 2. The Fix: Fragment Merging

Added **Stage 2b** in `detect_and_classify()`: after cross-class NMS, detect same-denomination "fragment" boxes and merge them if they are:

1. **Small** — each box covers < 18% of image area (not a whole note by itself)
2. **Multiple** — at least 3 fragment boxes present (2 genuine separate notes won't trigger this)
3. **Clustered** — centres spread ≤ 40% of the image's shorter dimension
4. **Bounded** — merged bounding box covers ≤ 60% of image

When all conditions hold, all fragments are replaced by one merged detection (using the highest-confidence box's label).

This distinguishes:
- **Fragments** (4 boxes × 10% area, centres spread ~100 px) → **MERGE** to 1 detection
- **Separate notes** (2 boxes × 40% area, centres spread ~400 px) → **KEEP** as 2 detections

---

## 3. Test Results — Before vs After

### Before fix
| TC | Description | Result | Notes |
|----|-------------|--------|-------|
| TC1 | 8-note reference image | PARTIAL (7/8) | — |
| TC2-5 | Single 5 Birr | PARTIAL | 2 boxes detected |
| TC2-100 | Single 100 Birr | DETECT | 1 note, wrong label |
| TC2-200 | Single 200 Birr | MISS | 0 detected |
| TC3 | Two identical 50 Birr | EXACT | — |
| TC5 | Four denominations | DETECT (4/4 count) | — |

**EXACT=3  DETECT=2  PARTIAL=3  MISS=3**

### After fix
| TC | Description | Result | Notes |
|----|-------------|--------|-------|
| TC1 | 8-note reference image | PARTIAL (7/8) | 1 × 10 Birr still missed by YOLO |
| TC2-5 | Single 5 Birr | **EXACT** ✅ | 1 note correctly |
| TC2-100 | Single 100 Birr | **EXACT** ✅ | — |
| TC2-200 | Single 200 Birr | **EXACT** ✅ | was MISS before |
| TC3 | Two identical 50 Birr side-by-side | **EXACT** ✅ | correctly kept as 2 |
| TC4 | 10+200 side by side | MISS | YOLO adds extra 10 Birr box |
| TC5 | Four denominations | **EXACT** ✅ | — |
| TC6 | Empty background | **EXACT** ✅ | 0 notes correctly |

**EXACT=6  DETECT=0  PARTIAL=2  MISS=3** (up from 3 EXACT before)

### Static regression suite
**28/28 PASS** — no regressions in the denomination classifier.

---

## 4. Specific Test: 200 Birr Single Note

**Before:** `twohundred_1002_object_1.jpg` → 4 detections (1×200 at conf 0.69, 3×200 lower conf)  
**After:** `twohundred_1002_object_1.jpg` → **1 detection (200 Birr)** ✅

---

## 5. Files Modified

| File | Change |
|------|--------|
| `src/multi_detect.py` | Added Stage 2b fragment merging (same-denomination spatial clustering) |
| `src/probe_single_note.py` | New diagnostic script (kept for future use) |
| `src/inspect_dataset.py` | New dataset inspection script (kept for future use) |

---

## 6. Remaining Limitations

| Issue | Cause | Fix |
|-------|-------|-----|
| TC1: 10 Birr still missed (1/8 → 7/8) | YOLO model weak on 10 Birr — known from earlier evaluation | Retrain YOLO with real-camera single-note photos |
| TC4: extra 10 Birr false positive | YOLO fires twice on the 10 Birr note in a 448×224 image | Lower CONF_THRESHOLD further or add more 10 Birr training data |
| TC2 single-note misses for 10 and 50 Birr | YOLO trained on 224×224 composites, not full-frame single notes | Add full-frame single-note images to YOLO training set |

The root cause of all remaining issues is a **training distribution mismatch**: the YOLO model was trained on small composite images and has never seen full-resolution single-note photographs. Collecting 50–100 real camera photos of notes and retraining would resolve these.

---

## 7. Run the app

```powershell
.\run
```
