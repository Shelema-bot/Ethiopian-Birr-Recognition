# Counterfeit-Note Screening Extension — Final Report

**Date:** December 2, 2026
**Project:** AI-Based Ethiopian Birr Recognition System
**Change:** Counterfeit-screening feature (architecture + honest unavailable state)

---

## 1. Whether counterfeit training data exists

**No.** After an exhaustive search, no counterfeit Ethiopian Birr images and no
authenticity-labeled data exist anywhere in this project:

| Location searched | Result |
|-------------------|--------|
| All project `dataset/` trees (raw, processed, ready, split, and the older unused test/train/validation tree) | Only denomination class folders: 5, 10, 50, 100, 200 (older tree also has an unused 500) |
| Filename search across the whole project for `counterfeit / fake / forgery / suspect / authentic / genuine` | Zero matches |
| `~/Downloads/` (all archives and subfolders) | Only `CV.zip`, `cvobject.zip` (the existing genuine-note sources) and unrelated non-currency archives; zero counterfeit-named content |
| Full annotation corpus of both source zips — **1,171 XML files, every `<name>` label** | Exactly 5 distinct labels: 5 (=233 objects), 10 (=206), 50 (=392), 100 (=414), 200 (=197). **Zero authenticity labels** |

## 2. Source and number of images

- **Genuine notes (denomination-labeled only):** ~5,127 processed crops from
  1,442 annotated objects across 1,171 source photographs (CV.zip +
  cvobject.zip). These are the images already used for denomination training.
- **Counterfeit notes: 0 images. 0 labels.**

All ~5,127 existing images are genuine notes used exclusively for denomination
recognition. Per the project's own constraints, ordinary denomination images
were NOT relabeled or treated as counterfeit examples, and no synthetic
"counterfeit" images were generated.

## 3. Whether a separate model was trained

**No — and deliberately so.** A binary authenticity model cannot be learned
from a single class. Training was stopped before starting, exactly as the
task specification required when suitable data is unavailable. No labels were
invented, and no untrained placeholder model file was created (verified by
test T23).

## 4. Independent evaluation results

Not applicable — no screening model exists, so there are no results to
report. No counterfeit-detection performance is claimed anywhere in the
application (verified by test T27, which fails the suite if any such claim
appears).

## 5. Whether the application supports authenticity screening

**The architecture is in place; the feature itself is honestly marked
"not yet available."** What was added:

### `src/authenticity.py` — screening module contract
- Result states: **Likely genuine**, **Potentially counterfeit**,
  **Unable to determine** (threshold 0.60; low-confidence output always
  degrades to "Unable to determine")
- Model contract for a future `models/authenticity_model.keras`
  (input 224×224×3 MobileNetV2 preprocessing; output 2-class softmax
  [genuine, counterfeit])
- `screen()` degrades safely: absent model, bad model, or any error →
  "Unable to determine" with an honest explanation — never a guess
- `DATA_REQUIREMENTS`: the 6 prerequisites for lawful, reliable training
  (documented source/permission, matched genuine set, several hundred
  images per class per denomination, per-note grouping to prevent split
  leakage, all-denomination coverage, varied-quality images)

### `app.py` — third tab "🛡️ Authenticity Screening"
- Denomination recognition (upload + camera + voice) fully preserved and
  unchanged, still using `birr_five_class_ft_best.keras` (87.01%)
- The authenticity tab shows an explicit
  **"Authenticity screening is not yet available"** card explaining that no
  reliably-labeled counterfeit dataset exists
- A "What data is required" expander lists the six prerequisites
- When a screening model is eventually dropped in, the tab automatically
  switches to an upload/camera screening flow with the three-state result,
  confidence, and limitations — no further code changes needed
- The required disclaimer is rendered in the sidebar, the authenticity tab,
  and the footer, verbatim: *"This system provides experimental AI-based
  currency screening only. It does not officially authenticate Ethiopian
  Birr. Results may be incorrect. If a note is suspected to be counterfeit,
  seek verification from an authorized financial institution."*
- "Potentially counterfeit" results always carry the message that they are
  NOT a confirmation of counterfeiting; no automated accusation of any person
  is possible from a prediction

### Test coverage
- Static suite: **28/28 PASS** (T01–T21 denomination as before; T22–T28 new:
  module parses, no fake model file, honest degradation, verbatim
  disclaimer, tab + honest state present, no false claims, denomination
  model intact)
- Runtime smoke test (Streamlit AppTest): app boots without exception,
  three tabs render, denomination model loads, disclaimer visible,
  unavailable card renders

## 6. Remaining limitations and required work

**Limitations of what was delivered:**
- The screening feature performs no authenticity analysis whatsoever in this
  version — by design, because that would be misleading
- Even once trained, any screening model will be an experimental aid, never
  an official authentication method

**Required to enable the feature (from `DATA_REQUIREMENTS`):**
1. A lawfully-sourced, documented dataset of counterfeit Ethiopian Birr
   images with permission for research use (e.g., central-bank or academic
   release)
2. A matched genuine set with comparable capture conditions
3. Several hundred images per class per denomination
4. Per-note grouping metadata to keep the same physical note out of both
   train and test splits
5. Coverage of all five denominations with per-denomination evaluation
   (precision, recall, F1, false-positive/false-negative rates)
6. Varied-quality images so the model can learn to return
   "Unable to determine" instead of guessing

**With such a dataset, the remaining work is:** train a separate screening
model (independent of the denomination model) per the contract in
`src/authenticity.py`, evaluate per denomination, and place the trained file
at `models/authenticity_model.keras` — the app will activate the screening
flow automatically.

## Preservation status

| Asset | Status |
|-------|--------|
| `models/birr_best.keras` | untouched (9.25 MB) |
| `models/birr_five_class_best.keras`, `birr_five_class_ft_best.keras` and all others | untouched |
| Original dataset | untouched; no new labels created |
| Upload, camera, and voice features | fully working (T19–T21, runtime smoke test) |

## Run the app

```powershell
venv\Scripts\streamlit.exe run app.py
```
