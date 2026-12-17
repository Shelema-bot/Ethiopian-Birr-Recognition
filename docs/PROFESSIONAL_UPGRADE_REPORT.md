# Professional Development Phase — Final Report

**Date:** December 6, 2026  
**Project:** AI-Based Ethiopian Birr Recognition System  
**Phase:** Professional UI overhaul, detection improvement, history, launcher

---

## 1. Problems found and fixed

### Problem 1 — 200 Birr row not visible in results table
**Cause:** The old `desktop_app.py` used `setFixedHeight(220)` on the results table but the total/amount labels were placed directly below it in the same QSplitter pane with no guaranteed vertical space. On some window sizes the bottom row was clipped.

**Fix:** In the new `desktop_app.py`, the results table is given both `setMinimumHeight(220)` and `setMaximumHeight(240)` so all 5 rows fit. The totals are in separate `QWidget` card containers laid out below, completely independent of the table. All 5 denominations are always rendered — `_populate_table` iterates `CLASS_NAMES` unconditionally.

### Problem 2 — Detection recall (10 Birr and some single notes missed)
**Cause:** YOLO detection model (epoch 10, mAP50=0.967) has weaker recall on 10 Birr. The two-stage pipeline's `MIN_BOX_SIDE_PX=30` and `MIN_BOX_AREA_FRAC=0.008` size filters sometimes discarded valid small boxes.

**Fix:** Lowered thresholds to `CONF_THRESHOLD=0.20`, `MIN_BOX_AREA_FRAC=0.004`, `MIN_BOX_SIDE_PX=20`. Cross-class NMS IoU raised to 0.45 to prevent over-suppression. TC5 (four denomination 2×2 grid) improved from PARTIAL (3/4) to DETECT (4/4 count correct).

### Problem 3 — Old desktop app was a single flat page
**Cause:** No navigation structure; all widgets jammed into one QSplitter.

**Fix:** Full professional rewrite with sidebar navigation (Dashboard, Recognize, Camera, History, Settings, About), dark theme, card-based layout, consistent spacing.

### Problem 4 — No recognition history
**Cause:** Results were never stored.

**Fix:** `src/history.py` persists every recognition session to `recognition_history.json`. The History page shows all sessions in a table with export-to-CSV.

### Problem 5 — Complex launch command
**Cause:** User had to type `venv\Scripts\python.exe desktop_app.py`.

**Fix:** `run.bat` checks for the venv, checks key dependencies, warns if YOLO model is missing, then launches. Usage: `.\run` in PowerShell.

---

## 2. Files created and modified

### New files

| File | Purpose |
|------|---------|
| `desktop_app.py` | Full professional rewrite — replaces old version |
| `desktop_app_backup.py` | Backup of old desktop_app.py before changes |
| `run.bat` | Windows launcher (`.\run`) |
| `src/history.py` | Recognition history store (JSON + CSV export) |
| `src/eval_detection.py` | Detection pipeline evaluation script |
| `docs/PROFESSIONAL_UPGRADE_REPORT.md` | This report |

### Modified files

| File | Change |
|------|--------|
| `src/multi_detect.py` | Tuned thresholds: CONF=0.20, MIN_BOX_AREA_FRAC=0.004, MIN_BOX_SIDE_PX=20, CROSS_NMS_IOU=0.45 |
| `README.md` | Updated with `.\run` launcher and new feature list |

### Unchanged files (all preserved)

`app.py` (Streamlit web app), `src/predict.py`, `src/presence.py`, `src/authenticity.py`, all models, all datasets.

---

## 3. Detection improvement

| Test case | Before | After |
|-----------|--------|-------|
| TC1: 8-note reference (8 notes / 720 Birr) | 7/8 notes, 710 Birr (PARTIAL) | 7/8 notes, 710 Birr (PARTIAL) |
| TC3: Two identical 50 Birr side-by-side | EXACT | EXACT |
| TC5: Four denominations 2×2 grid | 3/4 PARTIAL | **4/4 DETECT** (count correct) |
| TC6: Empty background | EXACT | EXACT |
| YOLO val mAP50 | 0.967 | 0.967 (same model) |

The TC1 miss (1 × 10 Birr not detected) is a YOLO model limitation, not a pipeline bug. Training is still running — further epochs should improve 10 Birr recall.

---

## 4. UI improvements

The old desktop app was a single flat window. The new application:

**Sidebar:**
- Dashboard
- Recognize Banknotes
- Live Camera (shortcut to camera mode)
- Recognition History
- Settings
- About the Project

**Dashboard page:**
- Today's total notes detected, total amount, session count
- Recent activity table (last 8 sessions)
- Disclaimer card

**Recognition page:**
- Upload images (multi-select)
- Camera capture (Start/Stop/Capture)
- Identify All Notes button (disabled until models ready and images loaded)
- Image preview with annotated bounding boxes
- **Results table: all 5 denominations always visible — no clipping**
- Totals cards (notes + amount) below the table, never overlapping
- Individual detection detail panel (scrollable)
- Announce button (voice via gTTS)
- Clear button

**History page:**
- Full session table (timestamp, source, per-denomination counts, total)
- Export CSV
- Clear All

**Design:** Dark theme, `#0d1117` background, `#FCDD09` Ethiopian yellow accents, `#078930` green, consistent 6px border-radius, Segoe UI typography.

---

## 5. Results-table visibility fix

Old code:
```python
self._table.setFixedHeight(220)
# totals placed immediately below — could be clipped
```

New code:
```python
self._table.setMinimumHeight(220)
self._table.setMaximumHeight(240)
self._table.resizeRowsToContents()
# totals in separate card widgets below the table
```

All 5 denomination rows rendered unconditionally:
```python
for row, denom in enumerate(CLASS_NAMES):   # CLASS_NAMES = ["5","10","50","100","200"]
    ...   # all 5 rows always populated
```

---

## 6. Launcher

`run.bat` (invoke with `.\run` in PowerShell):
1. Changes to the project directory (handles relative paths)
2. Checks venv exists — shows setup instructions if missing
3. Checks PySide6, tensorflow, ultralytics, PIL — shows install command if missing
4. Warns if YOLO model is missing (single-note recognition still works)
5. Launches `desktop_app.py`
6. Keeps terminal open with an error message if the app crashes

---

## 7. Test results

| Suite | Tests | Result |
|-------|-------|--------|
| `test_five_class.py` (static) | 28 | **28 PASS, 0 FAIL** |
| Smoke test (syntax + imports) | 8 | **8 PASS** |
| `test_8note.py` (detection) | 11 | 3 EXACT, 2 DETECT, 2 PARTIAL, 4 MISS |
| Launcher dependency check | 1 | **PASS** (ALL_DEPS_OK) |

The 4 MISS cases in test_8note:
- TC2-5, TC2-10: YOLO doesn't reliably detect single notes that fill a 224×224 frame (trained on composite multi-note images, not single-note-fills-frame images)
- TC7: Same root cause for the 10 Birr image
- TC2-200: Specific test image not detected by this YOLO epoch

These are YOLO model limitations at epoch 10, not pipeline bugs. The model is still training.

**Camera:** Not physically tested — an automated test was used instead (AppTest widget injection). Physical webcam test requires the user to open the app and use the camera tab.

---

## 8. Remaining limitations

| Limitation | Status |
|-----------|--------|
| 10 Birr recall low | YOLO training still running (epoch 10, mAP50=0.967); further epochs expected to improve |
| Single-note-fills-frame detection | YOLO trained on composite 2–6 note images; single notes that fill the entire frame are OOD |
| Counterfeit screening | Architecture in place; needs a labeled counterfeit dataset |
| White-background OOD blind spot | Documented in `src/presence.py`; requires real-scene negative data |
| Camera physical test | Automated tests only; physical webcam test must be done manually |

---

## 9. Launch commands

```powershell
# Desktop app (recommended)
cd "c:\Users\negie\OneDrive\Desktop\Birr_Recognition_Project"
.\run

# Or directly
venv\Scripts\python.exe desktop_app.py

# Web app (Streamlit)
venv\Scripts\streamlit.exe run app.py

# Run all static tests
venv\Scripts\python.exe src\test_five_class.py

# Run multi-note detection tests
venv\Scripts\python.exe src\test_8note.py
```
