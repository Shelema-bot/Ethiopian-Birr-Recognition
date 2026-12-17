# Webcam Camera Fix — Final Report

**Date:** December 2, 2026
**Project:** AI-Based Ethiopian Birr Recognition System
**Change:** Diagnosed and fixed the camera capture feature

---

## 1. The actual camera problem

The camera widget itself (`st.camera_input`, Streamlit 1.67.0) was wired
correctly to the prediction pipeline. The real defects were in the flow
around it:

| # | Defect | Effect |
|---|--------|--------|
| 1 | **"Retake photo" called `st.rerun()` only.** Streamlit's `st.camera_input` keeps its captured image across reruns, and the widget had no explicit `key`, so its value could never be cleared. | After the first photo, the app was permanently stuck showing the same capture — the camera felt broken: you couldn't take a second photo, and every "Identify" reused the stale image. This was the primary functional bug. |
| 2 | **Button labels used HTML entities** (`&#x1F50D; Identify Banknote`, `&#x1F504; Retake photo`, `&#x1F504; Upload a different image`). `st.button` labels are not HTML-decoded. | Buttons displayed literal garbage text like `&#x1F50D; Identify Banknote`. |
| 3 | **No state when the camera returned nothing** (permission denied, no device, busy webcam) — the tab just went blank below the widget. | Users got no hint about what to do when the camera didn't appear. |
| 4 | **No empty-capture guard** — a zero-byte capture would go straight into `PIL.Image.open`. | Potential confusing crash on malformed captures. |

## 2. What was changed (all in `app.py`)

- `st.camera_input(...)` now has an explicit **`key="denom_camera"`** and a
  `help` tooltip explaining browser permission
- **"Retake photo" now clears the widget properly**:
  `st.session_state.pop("denom_camera", None)` before `st.rerun()` — the
  camera returns to capture mode instead of looping the old photo
- **All button labels switched from HTML entities to literal emoji**
  (🔍 Identify Banknote, 🔄 Retake photo, 🔄 Upload a different image)
- **Guidance placeholder** rendered whenever no photo is waiting, with
  three concrete troubleshooting steps (allow access, check the 🎥 address-bar
  icon, close Zoom/Teams) and a pointer to the Upload tab
- **Zero-byte capture guard** with a clear error box
- Prediction pipeline is **unchanged and shared**: camera and upload both
  call the same `_run_prediction` → `_predict` (5-class model,
  5/10/50/100/200 Birr). No duplicate algorithm was created.

Not touched: model, dataset, voice output, authenticity tab, upload flow.

## 3. Automated test results

New suite `src/test_camera_flow.py` (Streamlit AppTest, injects real
banknote JPEGs into the camera widget exactly as a browser would):

| # | Test | Result |
|---|------|--------|
| 1 | No-camera state shows guidance, no crash | ✅ |
| 2 | `camera_input` widget + uploader present | ✅ |
| 3 | Camera capture (100 Birr image) → prediction **100 Birr**, confidence displayed | ✅ |
| 4 | Upload of the same image → **identical prediction** (same pipeline) | ✅ |
| 5 | Camera capture of a 50 Birr image → **50 Birr** | ✅ |
| 6 | Retake photo **clears camera state**, returns to capture mode | ✅ |

Regression checks: the full 28-test static suite passes (28/28) and the
app runtime smoke test passes (boots, 3 tabs, model loads, disclaimer).

## 4. Has a physical webcam been tested?

**No.** The automated tests simulate the browser's camera output at the
Streamlit level (the exact bytes a webcam capture would deliver). A
**manual test with your real webcam in Chrome is still required** — I
cannot operate a physical camera from this environment, and I am not
claiming otherwise.

## 5. How to test it yourself (Chrome on Windows)

1. Start the app (command below), then open
   **http://localhost:8501** in Chrome.
2. Go to the **📷 Live Camera** tab.
3. Chrome prompts for camera access the first time → click **Allow**.
   If it doesn't prompt or was previously blocked:
   - Click the 🎥/**camera icon** on the left of the address bar.
   - Set Camera to **Allow** and reload the page.
   - Or: `chrome://settings/content/camera` → ensure **localhost:8501**
     is in the Allow list (not Block), and the right webcam is selected.
4. Hold a banknote flat under good light, click **Take Photo**, then
   **🔍 Identify Banknote** — the denomination (5/10/50/100/200) and
   confidence should appear.
5. Click **🔄 Retake photo** — the app must return to live capture.
6. If the preview is black: close other apps using the webcam
   (Zoom, Teams, OBS), check Windows **Settings → Privacy → Camera**
   ("Let apps access your camera" and "Let desktop apps access your
   camera" both On), and try a different USB port.
7. If anything fails, the tab now shows troubleshooting guidance instead
   of a blank area, and the **📁 Upload Image** tab always works as a
   fallback.

## 6. Remaining errors / limitations

- No outstanding code errors. Physical-device verification (real webcam,
  real browser permission flow) is the only untested part.
- `use_container_width` on some widgets triggers a Streamlit deprecation
  notice in the console (cosmetic; removal planned for a future Streamlit
  upgrade — not changed now to avoid touching working layout code).
- Camera quality directly affects accuracy: blurry or dark captures will
  produce low-confidence results — this is expected model behaviour, and
  the low-confidence advisory already covers it.

## 7. Run the application

From the project root:

```powershell
venv\Scripts\streamlit.exe run app.py
```

Then open http://localhost:8501 in Chrome and use the 📷 Live Camera tab.
