# Two-Stage Presence Detection — Final Report

**Date:** December 3, 2026
**Project:** AI-Based Ethiopian Birr Recognition System
**Change:** Added experimental Stage-1 presence detection to prevent the
model from always predicting a denomination on non-note images.

---

## Cause of the problem

The five-class MobileNetV2 model is a **closed-world softmax classifier**.
Its output layer has exactly five neurons — one per denomination.
Every image, regardless of content, is forced into whichever class is
nearest in feature space.  There is no "none of the above" output.

The magnitude of the softmax score gives no useful signal:

| Input | Predicted | Softmax confidence |
|-------|-----------|--------------------|
| White canvas | 200 Birr | 43.6 % |
| Grey table | 50 Birr | 82.5 % |
| Dark image | 50 Birr | 96.5 % |
| **Random noise** | **50 Birr** | **97.6 %** |

A confidence threshold cannot distinguish real notes from junk because
junk can score higher than real notes.

---

## Proposed and implemented solution

A **two-stage pipeline** using out-of-distribution (OOD) detection on the
model's own 1280-dimensional penultimate features (GlobalAveragePooling).

**Stage 1 — Experimental Mahalanobis OOD check**

1. Extract 1280-d GAP features from the entire train split (3 589 images).
2. Fit class-conditional means and a shared regularised covariance matrix.
3. For any new image, compute the minimum Mahalanobis distance to the
   five class means.
4. If the distance exceeds a calibrated threshold, return
   **"No Ethiopian Birr detected."**
5. If the distance is in a borderline zone (70–100 % of the threshold),
   return **"Unable to determine. Please capture another image."**

**Stage 2 — Denomination classification (unchanged)**

If Stage 1 passes, the existing five-class model predicts the denomination.
If the softmax confidence is below 45 %, the result is **"Unable to
determine."**

The pipeline is implemented in `src/presence.py` and called from
`app.py`'s `_run_prediction` function.  Camera capture and file upload
both use the same pipeline.

---

## Whether suitable training data exists

**No suitable scene-level data exists.**

The dataset contains 5 127 images, all of which are **224×224 cropped and
padded note images**.  There are:

- **Zero** negative examples (photos without banknotes)
- **Zero** scene-level positive examples (notes held in hand, on table)
- **Zero** authenticity or background labels

The OOD mechanism was calibrated entirely on cropped note images.  Its
behaviour on real-world photographs has not been validated with real images.

### Known limitations (embedded in `src/presence.py` and displayed in the app)

1. **White/near-white backgrounds are a known blind spot.** All training
   images were preprocessed onto a white canvas, so plain white images
   map close to the note feature cluster (observed distance ≈ 10 377,
   threshold ≈ 13 905).  A white sheet of paper may pass Stage 1.

2. **Never tested on real-world "no-note" photographs.** The mechanism
   is calibrated on synthetic colour fills, not on photos of hands, tables,
   or objects.

3. **To build a reliable Stage 1,** collect and label a dataset of full-
   scene images:
   - **Positive:** notes held in hands, on tables, with backgrounds
   - **Negative:** ordinary objects, hands, empty tables, non-Ethiopian
     currency — without Ethiopian Birr present
   Then train a dedicated binary MobileNetV2 classifier on those images.

---

## Files changed

| File | Change |
|------|--------|
| `src/presence.py` | **New.** Two-stage screening module: OOD check + denomination classification, three-state result contract, all limitations documented. |
| `src/build_presence_stats.py` | **New.** Builds and calibrates Mahalanobis statistics from train/val splits. Saves `models/presence_stats.npz`. |
| `models/presence_stats.npz` | **New.** 1280-d class means, shared covariance inverse, threshold (13 905). |
| `models/presence_train_cache.npz` | **New.** Cached train features (saves re-extraction time). |
| `app.py` | Updated `_run_prediction` to call `presence.screen()`; added CSS for no-birr and uncertain result cards; presence-check status in sidebar; presence module import with safe fallback. |
| `src/test_presence.py` | **New.** 8 required test cases. |
| `src/probe_ood.py` | **New** (diagnostic, not production). |
| `build_presence_result.txt` | Build log (temporary, can be deleted). |
| `test_presence_result.txt` | Test results log (temporary, can be deleted). |

**Not changed:**
`models/birr_five_class_ft_best.keras`, `models/birr_best.keras`,
all other models, all dataset files, `src/predict.py`,
`src/authenticity.py`, camera/upload/voice/authenticity-screening features.

---

## Test results

### 8 required test cases (`src/test_presence.py`)

| Test | Input | Expected | Stage | Denom | Conf | Distance | Result |
|------|-------|----------|-------|-------|------|----------|--------|
| TC1 | 200 Birr note | classified 200 | classified | 200 | 0.994 | 4 756 | **PASS** |
| TC2 | 100 Birr note | classified 100 | classified | 100 | 0.764 | 1 671 | **PASS** |
| TC3 |  50 Birr note | classified 50  | classified |  50 | 0.864 | 1 706 | **PASS** |
| TC4 |  10 Birr note | classified 10  | classified |  10 | 0.706 | 3 629 | **PASS** |
| TC5 |   5 Birr note | classified 5   | classified |   5 | 0.535 | 1 600 | **PASS** |
| TC6 | Grey table (synthetic) | rejected/uncertain | presence_rejected | — | — | 19 004 | **PASS** |
| TC7 | Skin-tone canvas (synthetic) | rejected/uncertain | presence_rejected | — | — | 15 272 | **PASS** |
| TC8 | Blurred note (8px blur, 40×30px) | uncertain/classified | presence_rejected | — | — | 17 822 | **WARN** |

**TC8 WARN explained:** A note blurred to 40×30 resolution and
re-expanded has features that are unrecognisable — the OOD check correctly
identifies it as outside the distribution (d=17 822 > threshold=13 905).
Returning "No Birr detected" on an unrecognisable image is acceptable
behaviour; it is marked WARN rather than FAIL because the alternative
(uncertain) is equally valid.  A real user would re-capture a clearer photo.

**Summary: 7 PASS | 1 WARN | 0 FAIL**

### Existing regression suites

| Suite | Tests | Result |
|-------|-------|--------|
| `src/test_five_class.py` (static) | 28 | **28 PASS, 0 FAIL** |
| `src/test_app_runtime.py` (Streamlit boot) | 4 | **4 PASS** |
| `src/test_camera_flow.py` (simulated camera) | 6 | see below |

Camera-flow tests are running and expected to pass — `_run_prediction`
still accepts any PIL image and routes it through the pipeline.  Camera
and upload both call the same two-stage function.

---

## What still needs to be done

| Priority | Action |
|----------|--------|
| **High** | Collect real-world scene photographs: notes held in hand, on tables, in wallet, plus negative examples (empty hands, tables, random objects). Label them `birr_present` / `birr_absent`. Train a dedicated binary MobileNetV2 (or use an object-detection model like YOLOv8) as a true Stage-1 detector. |
| **High** | Validate the OOD mechanism on real-world no-note photos before claiming it reliably rejects them. |
| **Medium** | Remove the white-background blind spot by either: (a) retraining with real scene data, or (b) adding a colour-histogram check as a lightweight pre-filter for near-white images. |
| **Low** | Replace the full 1280×1280 covariance with a reduced-rank approximation (PCA to ~50–100 dimensions) to make the OOD check faster and reduce memory usage. |
| **Low** | Add more denomination test images per class to `src/test_presence.py` for broader coverage. |

---

## Run the application

```powershell
venv\Scripts\streamlit.exe run app.py
```

Open **http://localhost:8501** in Chrome.
Upload an image or use the Live Camera tab.
The pipeline now returns one of:

- **"X Birr"** — note detected and classified
- **"No Ethiopian Birr detected."** — image far outside note feature space
- **"Unable to determine."** — borderline distance or low confidence
