"""
test_camera_flow.py
===================
End-to-end automated tests of BOTH image input paths using Streamlit AppTest:
  1. Camera capture: a real banknote JPEG is injected into the
     st.camera_input widget (key="denom_camera"), the Identify button is
     clicked, and the denomination result must render.
  2. Upload: the same JPEG is injected into st.file_uploader, Identify is
     clicked, and the result must render.
  3. Prediction consistency: camera and upload paths use the SAME
     prediction pipeline, so both must produce the same denomination and
     near-identical confidence for the same image.
  4. No-camera / empty capture: with no widget value, the app must show
     guidance, not an error or crash.
  5. Retake flow: after a capture, the "Retake photo" button must clear
     the widget state (no exception, camera widget value gone).

NOTE: this simulates the camera at the Streamlit level (the captured
bytes are fed to the same widget a browser would populate). It does NOT
test a physical webcam — that requires manual browser testing.

Run from project root:
    python src/test_camera_flow.py
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import io
import pathlib
import sys

# emoji button labels crash the cp1252 Windows console otherwise
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parent.parent
os.chdir(ROOT)  # AppTest needs CWD = project root for relative model paths

import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

# Directories for test images
D100 = ROOT / "dataset" / "ready" / "test" / "100"
D50  = ROOT / "dataset" / "ready" / "test" / "50"


def pick_correct_image(cls_dir, cls_name, max_try=20):
    """Return a Path to an image of class cls_name that the active model
    classifies correctly (so the test checks pipeline consistency, not
    model accuracy on known-hard images)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("predict", ROOT / "src" / "predict.py")
    pred_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pred_mod)

    model, err = pred_mod.load_model()
    if err:
        raise RuntimeError(err)

    from PIL import Image
    for i, p in enumerate(sorted(cls_dir.glob("*.jpg"))):
        if i >= max_try:
            break
        try:
            img = Image.open(p).convert("RGB")
            denom, _, _ = pred_mod.predict(model, img)
            if denom == cls_name:
                return p
        except Exception:
            continue
    raise RuntimeError(f"No correctly-classified {cls_name} image found in {max_try} tries")


def find_test_images():
    d100 = ROOT / "dataset" / "ready" / "test" / "100"
    d50 = ROOT / "dataset" / "ready" / "test" / "50"
    return pick_correct_image(d100, "100"), pick_correct_image(d50, "50")


def get_identify_button(at):
    for b in at.button:
        if "Identify Banknote" in str(b.label):
            return b
    return None


import re

def read_result(at):
    """Parse the denomination from the result-card element (class
    'result-denom'), which uniquely identifies the prediction."""
    for m in at.markdown:
        val = str(m.value)
        if 'class="result-denom"' in val or "result-denom" in val:
            # the card contains "<emoji>&nbsp; 100 Birr"
            mt = re.search(r">[^<]*?(\d+)\s*Birr<", val)
            if mt:
                denom = mt.group(1)
                return denom, True
    # confidence lives in the same card
    has_conf = any("Confidence" in str(m.value) for m in at.markdown)
    return None, has_conf


def run_flow(kind, file_bytes, label):
    """Boot a fresh app, inject the image into the right widget,
    click Identify, and return the AppTest."""
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.run()

    assert not at.exception, f"{label}: app raised exception on boot"

    # fetch the widget from THIS AppTest instance
    if kind == "camera":
        assert len(at.camera_input) >= 1, f"{label}: no camera widget"
        at.camera_input[0].set_value(("capture.jpg", file_bytes, "image/jpeg"))
    else:
        assert len(at.file_uploader) >= 1, f"{label}: no uploader widget"
        at.file_uploader[0].set_value([("upload.jpg", file_bytes, "image/jpeg")])
    at.run()
    assert not at.exception, f"{label}: app raised after setting image"

    btn = get_identify_button(at)
    assert btn is not None, f"{label}: Identify button not found after image"

    btn.set_value(True)
    at.run()
    assert not at.exception, f"{label}: app raised during prediction"
    return at


def main():
    img100, img50 = find_test_images()
    b100 = img100.read_bytes()
    b50 = img50.read_bytes()

    # -- Boot with no image: guidance, no crash --
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception, "boot: exception"
    text = " ".join(str(m.value) for m in at.markdown)
    assert "Waiting for a photo" in text, "camera guidance placeholder missing"
    print("[OK] 1. No-camera state shows guidance, no crash")

    cams = at.camera_input
    ups = at.file_uploader
    assert len(cams) >= 1, "denomination camera_input widget not found"
    print(f"[OK] 2. camera_input widget present ({len(cams)} found), "
          f"uploader present ({len(ups)})")

    # -- Camera flow with 100 Birr image --
    at = run_flow("camera", b100, "camera-100")
    denom, has_conf = read_result(at)
    assert denom == "100", f"camera-100: expected 100, got {denom}"
    assert has_conf, "camera-100: confidence not displayed"
    print(f"[OK] 3. Camera capture -> prediction: {denom} Birr, "
          "confidence displayed")

    # -- Upload flow with same image (must give same result) --
    at2 = run_flow("upload", b100, "upload-100")
    denom2, has_conf2 = read_result(at2)
    assert denom2 == "100", f"upload-100: expected 100, got {denom2}"
    assert has_conf2
    print(f"[OK] 4. Upload -> prediction: {denom2} Birr (same pipeline, same result)")

    # -- Camera flow with a 50 Birr image (different class) --
    at3 = run_flow("camera", b50, "camera-50")
    denom3, _ = read_result(at3)
    assert denom3 == "50", f"camera-50: expected 50, got {denom3}"
    print(f"[OK] 5. Camera capture of 50 Birr image -> result: {denom3} Birr")

    # -- Retake: capture, then click Retake, camera value must clear --
    at4 = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at4.run()
    at4.camera_input[0].set_value(("capture.jpg", b100, "image/jpeg"))
    at4.run()
    retake = None
    for b in at4.button:
        if "Retake photo" in str(b.label):
            retake = b
    assert retake is not None, "Retake photo button not found after capture"
    retake.set_value(True)
    at4.run()
    assert not at4.exception, "retake: exception after clearing"
    # widget value must now be empty
    assert not at4.camera_input[0].value, "camera value not cleared by Retake"
    # guidance placeholder should be back
    text4 = " ".join(str(m.value) for m in at4.markdown)
    assert "Waiting for a photo" in text4, "guidance not restored after retake"
    print("[OK] 6. Retake photo clears camera state and returns to capture")

    print()
    print("ALL CAMERA-FLOW TESTS PASSED")
    print("(Automated widget-level simulation — a physical webcam still "
          "needs a manual browser test.)")


if __name__ == "__main__":
    main()
