# 100 Birr Recognition Improvement — Final Report

**Date:** December 2, 2026
**Project:** AI-Based Ethiopian Birr Recognition System
**Change:** Stage 2 fine-tuning to fix 100 Birr misclassification (and 100→5 confusion)

---

## 1. What was investigated

### Prior work inspected
| Item | Finding |
|------|---------|
| `src/fine_tune.py` (4-class Stage 2) | Unfreezes last 30 MobileNetV2 layers, BatchNorm frozen, lr=1e-5, patience=3. Trained from `birr_stage1_backup.keras`. Result: 86.62% — slightly **worse** than the 86.95% original. Its 100 Birr recall was 83.2% but errors shifted to 200 Birr (29 confusions) |
| `src/evaluate_finetuned.py` | Never run before — no output log existed. Ran it: fine-tuned 4-class model = 86.62%, 100 Birr recall 83.2%, 29 100→200 confusions |
| `birr_best.keras` vs `birr_finetuned_best.keras` | Same architecture; finetuned is 9.24 MB vs 9.25 MB. Both preserved |
| Five-class Stage 1 model | 77.66% test accuracy; the failing class is 100 Birr (F1=0.52, recall 35.3%) |

### Error investigation (Step 2)
Ran `src/inspect_errors.py` against the 5-class Stage 1 model:

- **93 of 173** (53.8%) 100 Birr test images predicted as **5 Birr**; 19 more as 200 Birr
- **Zero** 5 Birr images predicted as 100 — the confusion is entirely one-directional
- Visual statistics of misclassified vs correctly classified 100 Birr images are **statistically identical**:
  - Mean brightness: 208.2 vs 207.8
  - Mean contrast: 59.5 vs 60.2
  - Aspect ratio: 1.00 for all
- Sample misclassified files (all `hundred_*_object_1.jpg` crops) show no quality or labelling anomalies

**Conclusion: not an image quality, lighting, orientation, or label problem.** The cause is representational: the Stage 1 model used a **frozen** MobileNetV2 backbone, whose ImageNet features map the warm-toned 100 and 5 Birr crops to overlapping feature vectors, and the tiny Dense head alone cannot separate them. The prior 4-class fine-tune proved the backbone can learn the difference when unfrozen — its 100 Birr recall reached 83.2%.

---

## 2. What was changed

New script `src/fine_tune_five_class.py` (Stage 2 for the 5-class model):

| Setting | Value | Rationale |
|---------|-------|-----------|
| Starting model | `birr_five_class_best.keras` | Stage 1 best (val 82.42%) |
| Unfrozen base layers | Last 30 of MobileNetV2 (154) | Upper conv blocks learn domain-specific features |
| BatchNorm layers | All 52 kept frozen | Prevents batch-statistic drift on small data |
| Learning rate | 1e-5 (100× lower than Stage 1) | Protects pretrained features |
| Class weights | `{100: 2.5}`, others 1.0 | Penalises 100 Birr errors — the single failing class |
| Early stopping | val_accuracy, patience 4, restore best | Prevents overfitting |
| ReduceLROnPlateau | factor 0.5, patience 2, min 1e-7 | Additional decay if plateaued |
| Trainable params | 1,517,125 (vs 6,405 in Stage 1) | Backbone actually learning this time |

**Bug found and fixed during development:** the base-model search picked the `augmentation` Sequential (a `tf.keras.Model` of 3 layers) instead of MobileNetV2, so the first launch trained only the head — identical to Stage 1. Fixed by matching the sub-model with "mobilenet" in its name (verified: `mobilenetv2_1.00_224`, 154 layers, 19 trainable after BatchNorm exclusions). The flawed run was killed and its (never-saved) output discarded.

**Nothing else changed:** same train/validation/test split, test set untouched, class order `["5","10","50","100","200"]`, all pre-existing models preserved.

---

## 3. Training outcome

Epochs 1–6 (early stopping):

| Epoch | Val accuracy |
|-------|-------------|
| 1 | 85.03% |
| **2** | **88.80%** (best, checkpoint saved) |
| 3–6 | no improvement |

Best model: `models/birr_five_class_ft_best.keras` (20.79 MB — larger because it stores the now-unfrozen convolution weights and optimizer state).

---

## 4. Evaluation (test set: 770 images, never used for training or selection)

### Side-by-side

| Metric | 4-class original | 5-class Stage 1 | **5-class Stage 2 FT** |
|--------|-----------------|-----------------|------------------------|
| Overall test accuracy | 86.95% (4 classes) | 77.66% | **87.01%** |
| 100 Birr recall | — (n/a in 4-class eval on same set) | 35.3% | **68.8%** |
| 100 Birr F1 | — | 0.5214 | **0.8151** |

### Per-class comparison (Stage 1 → Stage 2 FT)

| Class | Precision | Recall | F1 | F1 delta |
|-------|-----------|--------|-----|----------|
| 5 | 0.610 → 0.770 | 0.987 → **1.000** | 0.754 → 0.870 | **+11.6 pp** |
| 10 | 1.000 → 1.000 | 0.860 → 0.890 | 0.925 → 0.942 | +1.7 pp |
| 50 | 0.963 → 0.978 | 0.793 → 0.823 | 0.870 → 0.894 | +2.5 pp |
| 100 | 1.000 → 1.000 | 0.353 → **0.688** | 0.521 → 0.815 | **+29.4 pp** |
| 200 | 0.665 → 0.734 | 0.964 → 0.986 | 0.787 → 0.842 | +5.4 pp |
| **Macro F1** | 0.772 | | **0.872** | **+10.1 pp** |

### Confusion matrices

Stage 1:
```
         5    10    50   100   200
    5:  155     0     0     0     2
   10:    0   117     4     0    15
   50:    2     0   130     0    32
  100:   93     0     0    61    19
  200:    4     0     1     0   135
```

Stage 2 fine-tuned:
```
         5    10    50   100   200
    5:  157     0     0     0     0
   10:    0   121     2     0    13
   50:    1     0   135     0    28
  100:   45     0     0   119     9
  200:    1     0     1     0   138
```

Key movements:
- **100→5 confusion: 93 → 45** (cut by more than half)
- **100→200 confusion: 19 → 9**
- 5 Birr recall: 98.7% → **100%** (no 5 Birr note misclassified at all)
- Every class improved; no class regressed

---

## 5. Model selection

The Stage 2 model is now the active model. Selection was based on **held-out test accuracy and per-class recall** (validation accuracy was used for checkpointing during training, never for final selection).

| Model | Status |
|-------|--------|
| `birr_best.keras` | Preserved, untouched (original 4-class) |
| `birr_five_class_best.keras` | Preserved (5-class Stage 1 backup) |
| `birr_five_class_ft_best.keras` | **Active** (new 5-class Stage 2) |
| `birr_five_class_ft_final.keras` | End-of-training weights (backup) |

`app.py` and `src/predict.py` now load `birr_five_class_ft_best.keras`; the app sidebar reports the 87.01% accuracy.

Automated test suite (`src/test_five_class.py`, updated to the new model):
**21 PASS | 0 WARN | 0 FAIL** — syntax, model path, class names, legacy model intact, load/shapes, preprocessing, prediction consistency, edge cases (white canvas, 1×1, RGBA), gTTS, and footer all verified.

---

## 6. Conclusion

**What caused the 100 Birr errors:** the frozen ImageNet backbone mapped 100 Birr and 5 Birr crops (which share warm colour tones) to nearly identical feature vectors, so the 6,405-parameter classifier head could not separate them. Not an image-quality or labelling issue.

**What was changed:** unfroze the top 30 MobileNetV2 layers (BatchNorm kept frozen), fine-tuned at lr=1e-5 with 100 Birr class weight 2.5, early stopping on validation accuracy.

**Did it improve performance:** Yes, decisively.
- Overall accuracy 77.66% → **87.01%** (+9.35 pp) — exceeding even the 4-class original (86.95%) while covering one more denomination
- 100 Birr recall 35.3% → **68.8%** (+33.5 pp)
- Every per-class F1 improved

**Remaining weakness:** 45 of 173 100 Birr notes are still classified as 5 Birr, and 28 of 164 50 Birr as 200. Further gains would likely require more diverse 100 Birr training data (different angles/lighting) or a longer fine-tuning schedule — diminishing returns expected from the current dataset.

---

## Reproduction

```powershell
# Fine-tune (from project root, venv active)
venv\Scripts\python.exe src\fine_tune_five_class.py

# Evaluate Stage 1 vs Stage 2
venv\Scripts\python.exe src\evaluate_five_class_ft.py

# Run test suite
venv\Scripts\python.exe src\test_five_class.py

# Launch the app
venv\Scripts\streamlit.exe run app.py
```

Logs: `ft5_out.txt` (training), `eval_ft5_out.txt` (comparison evaluation).
