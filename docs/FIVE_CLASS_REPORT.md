# Five-Class Ethiopian Birr Recognition — Final Report

**Date:** December 2, 2026  
**Project:** AI-Based Ethiopian Birr Recognition System  
**Change:** Addition of 5 Birr denomination (4-class → 5-class)

---

## Step 1 — Dataset Inspection & 5 Birr Data Extraction

### Source
Two annotation archives (`CV.zip`, `cvobject.zip`) in `~/Downloads/` were scanned
for Pascal-VOC XML files. Every `<name>5</name>` annotation with a valid bounding
box and a matching image file was extracted.

### Results

| Metric | Value |
|--------|-------|
| Annotations labeled "5" found | 1,046 |
| Annotations with valid bounding boxes | 1,045 |
| Images extracted to `dataset/raw/5/` | **1,045** |

No synthetic or augmented images were created. All 1,045 images are genuine
crops from real source photographs.

**Script:** `src/add_five_birr.py`

---

## Step 2 — Data Split and Preprocessing

The same methodology used for the existing four classes was applied.

### Split strategy
Images were grouped by their source photograph filename before splitting, so
no two crops from the same photo appear in both train and test. Ratio: **70 / 15 / 15**.

### Split counts

| Split | 5 | 10 | 50 | 100 | 200 | Total |
|-------|---|----|----|-----|-----|-------|
| train | 731 | 709 | 711 | 708 | 730 | 3,589 |
| val   | 157 | 157 | 162 | 146 | 146 | 768 |
| test  | 157 | 136 | 164 | 173 | 140 | 770 |

### Preprocessing
Each crop was resized to fit within 224×224 (preserving aspect ratio) and
pasted onto a white canvas — identical to the existing pipeline in
`src/prepare_images.py`. Zero preprocessing errors across all 5,127 images.

**Output:** `dataset/split/5/` and `dataset/ready/5/`

---

## Step 3 — Model Training

### Architecture
MobileNetV2 (ImageNet weights, frozen) + GlobalAveragePooling2D + Dropout(0.3)
+ Dense(**5**, softmax). Only the classification head (6,405 parameters) was
trained in this stage. Total model size: 8.64 MB.

| Component | Value |
|-----------|-------|
| Base model | MobileNetV2 (frozen) |
| Trainable params | 6,405 (25.02 KB) |
| Batch size | 32 |
| Optimizer | Adam (lr=0.001) |
| Early stopping patience | 5 epochs |
| Max epochs | 20 |
| Stopped at epoch | 10 |
| Best epoch | **5** |

### Training progression

| Epoch | Train Acc | Val Acc | Checkpoint saved |
|-------|-----------|---------|-----------------|
| 1 | 65.81% | 67.71% | ✅ |
| 2 | 86.85% | 70.44% | ✅ |
| 3 | 90.19% | 79.43% | ✅ |
| 4 | 92.11% | 79.69% | ✅ |
| 5 | 94.08% | **82.42%** | ✅ best |
| 6–10 | 94–95% | 79–82% | ❌ no improvement |
| 10 | — | — | Early stop |

**Saved models:**
- `models/birr_five_class_best.keras` — Epoch 5 weights (9.26 MB)
- `models/birr_five_class_final.keras` — Epoch 10 weights (9.26 MB)
- `models/birr_best.keras` — original 4-class model, **untouched** (9.25 MB)

**Script:** `src/train_five_class.py`

---

## Step 4 — Evaluation

### Overall results

| Metric | Value |
|--------|-------|
| Test loss | 0.5576 |
| **Test accuracy** | **77.66%** |
| Four-class baseline | 86.95% |
| Accuracy drop | −9.29 pp |

### Per-class breakdown

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| 5 Birr | 0.610 | **0.987** | 0.754 | 157 |
| 10 Birr | **1.000** | 0.860 | 0.925 | 136 |
| 50 Birr | 0.963 | 0.793 | 0.870 | 164 |
| 100 Birr | **1.000** | 0.353 | 0.521 | 173 |
| 200 Birr | 0.665 | **0.964** | 0.787 | 140 |
| **Macro avg** | 0.848 | 0.791 | 0.771 | 770 |

### Confusion matrix

```
         5    10    50   100   200
    5:  155     0     0     0     2
   10:    0   117     4     0    15
   50:    2     0   130     0    32
  100:   93     0     0    61    19
  200:    4     0     1     0   135
```

### Key findings

1. **10 Birr and 50 Birr** perform well (F1 ≥ 0.87) — no significant change
   from the four-class model.
2. **5 Birr** achieves 98.7% recall (nearly all 5 Birr notes are caught), but
   precision is only 61% because 93 of 173 **100 Birr** notes are misclassified
   as 5 Birr.
3. **100 Birr** is the main weakness — recall drops to 35.3%. The 100 Birr
   and 5 Birr crops share visual similarities in this dataset (similar colour
   tones / aspect ratios) that the frozen MobileNetV2 head has not fully
   resolved with Stage 1 training alone.
4. **200 Birr** recall is high (96.4%) but precision drops to 66.5% due to
   10 Birr and 50 Birr bleed-over.

### Verdict
**MARGINAL** (77.66% — above the 70% minimum threshold, below the 80% ideal).
The system is usable but the 100 Birr class requires improvement before
production deployment.

**Recommended next step:** Stage 2 fine-tuning — unfreeze the top layers of
MobileNetV2 and retrain at a lower learning rate (1e-5), which typically
recovers 5–10 accuracy points for transfer-learning models on new domains.

**Script:** `src/evaluate_five_class.py`  
**Output log:** `eval5_out.txt`

---

## Step 5 — Application Update

### Files changed

| File | Change |
|------|--------|
| `app.py` | `MODEL_PATH` → `birr_five_class_best.keras`; `CLASS_NAMES` → `["5","10","50","100","200"]`; hero subtitle, sidebar, and footer updated to list all 5 denominations |
| `src/predict.py` | Same `MODEL_PATH` and `CLASS_NAMES` update; `LEGACY_MODEL_PATH` reference kept for documentation |

### App features unchanged
- Upload tab (JPG/JPEG/PNG)
- Live camera tab
- Confidence colour coding (green ≥ 80%, yellow ≥ 55%, red < 55%)
- All-class probability bar chart (now shows 5 bars)
- Voice announcement via gTTS: *"The recognized banknote is X Ethiopian Birr."*
- Low-confidence advisory

---

## Step 6 — Automated Test Suite

**Script:** `src/test_five_class.py`  
**Result: 21 PASS | 0 WARN | 0 FAIL**

| # | Test | Result |
|---|------|--------|
| T01 | app.py syntax check | PASS |
| T02 | src/predict.py syntax check | PASS |
| T03 | MODEL_PATH → birr_five_class_best.keras | PASS |
| T04 | CLASS_NAMES == ["5","10","50","100","200"] | PASS |
| T05 | Legacy birr_best.keras intact (9.25 MB) | PASS |
| T06 | Five-class model file exists (9.26 MB) | PASS |
| T07 | Model loads without error | PASS |
| T08 | Model input shape (None, 224, 224, 3) | PASS |
| T09 | Model output shape (None, 5) | PASS |
| T10 | preprocess_image shape → (1, 224, 224, 3) | PASS |
| T11 | preprocess_image pixel range [−1, 1] | PASS |
| T12 | predict() denomination in CLASS_NAMES | PASS |
| T13 | predict() confidence in (0, 1] | PASS |
| T14 | predict() all_probs sum ≈ 1.0 (5 classes) | PASS |
| T15 | predict() top class matches argmax | PASS |
| T16 | White canvas image handled | PASS |
| T17 | 1×1 pixel image handled | PASS |
| T18 | RGBA image converted to RGB | PASS |
| T19 | gTTS importable | PASS |
| T20 | TTS produces MP3 for "5 Ethiopian Birr" | PASS |
| T21 | app.py footer lists all 5 denominations | PASS |

---

## Summary

| Item | Status |
|------|--------|
| 5 Birr data extracted | ✅ 1,045 genuine images |
| Data split (70/15/15) | ✅ no data leakage |
| Preprocessing | ✅ 0 errors |
| Model trained | ✅ best val_acc 82.42% at Epoch 5 |
| Original model preserved | ✅ birr_best.keras untouched |
| Test accuracy | ⚠️ 77.66% (marginal) |
| App updated | ✅ 5-class, voice output works |
| All tests passing | ✅ 21/21 |

### To launch the app
```powershell
# From project root with venv active:
venv\Scripts\streamlit.exe run app.py
```

### To improve accuracy further
```powershell
# After implementing Stage 2 fine-tuning in train_five_class.py:
venv\Scripts\python.exe src\train_five_class.py
venv\Scripts\python.exe src\evaluate_five_class.py
```
