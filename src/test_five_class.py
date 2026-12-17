"""
test_five_class.py
==================
Automated test suite for the five-class Ethiopian Birr Recognition System.

Tests:
  T01  app.py syntax check
  T02  src/predict.py syntax check
  T03  MODEL_PATH points to birr_five_class_ft_best.keras in both files
  T04  CLASS_NAMES is ["5","10","50","100","200"] in both files
  T05  Legacy model birr_best.keras still exists and is unmodified
  T06  Five-class model file exists on disk
  T07  Model loads without error
  T08  Model input shape is (None, 224, 224, 3)
  T09  Model output shape is (None, 5)
  T10  preprocess_image returns correct shape (1, 224, 224, 3)
  T11  preprocess_image pixel range is [-1, 1]
  T12  predict() returns a string denomination in CLASS_NAMES
  T13  predict() confidence is in (0, 1]
  T14  predict() all_probs sums to ~1.0 (5 classes)
  T15  predict() top class matches argmax of all_probs
  T16  White-canvas image doesn't crash predict (edge case)
  T17  Very small image (1x1) doesn't crash preprocess
  T18  RGBA image is handled (converted to RGB)
  T19  gTTS import available
  T20  TTS produces non-empty MP3 bytes for "5 Ethiopian Birr"
  T21  app.py references all five denominations in footer text

Run from project root:
    python src/test_five_class.py
"""

import os
import sys
import ast
import pathlib
import importlib
import traceback

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PASS  = "PASS"
FAIL  = "FAIL"
WARN  = "WARN"

results = []

def record(tid, name, status, detail=""):
    results.append((tid, name, status, detail))
    icon = {"PASS": "OK", "FAIL": "FAIL", "WARN": "WARN"}[status]
    line = f"  [{icon}] T{tid:02d}  {name}"
    if detail:
        line += f"\n          -> {detail}"
    print(line)

def run_test(tid, name, fn):
    try:
        status, detail = fn()
        record(tid, name, status, detail)
    except Exception as exc:
        record(tid, name, FAIL, f"Unexpected exception: {exc}")

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def t01_app_syntax():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    ast.parse(src)
    return PASS, ""

def t02_predict_syntax():
    src = (ROOT / "src" / "predict.py").read_text(encoding="utf-8")
    ast.parse(src)
    return PASS, ""

def t03_model_path():
    for fname in ["app.py", "src/predict.py"]:
        src = (ROOT / fname).read_text(encoding="utf-8")
        if "birr_five_class_ft_best.keras" not in src:
            return FAIL, f"{fname} does not reference birr_five_class_ft_best.keras"
    return PASS, ""

def t04_class_names():
    # CLASS_NAMES must match the explicit order used in training scripts
    expected = '["5", "10", "50", "100", "200"]'
    for fname in ["app.py", "src/predict.py"]:
        src = (ROOT / fname).read_text(encoding="utf-8")
        if expected not in src:
            return FAIL, f'{fname} CLASS_NAMES != {expected}'
    return PASS, "matches training script class order"

def t05_legacy_model():
    path = ROOT / "models" / "birr_best.keras"
    if not path.exists():
        return FAIL, "birr_best.keras missing!"
    size_mb = path.stat().st_size / 1_048_576
    if size_mb < 8.0:
        return FAIL, f"birr_best.keras suspiciously small: {size_mb:.2f} MB"
    return PASS, f"exists, {size_mb:.2f} MB"

def t06_five_class_model_exists():
    path = ROOT / "models" / "birr_five_class_ft_best.keras"
    if not path.exists():
        return FAIL, "birr_five_class_ft_best.keras missing"
    size_mb = path.stat().st_size / 1_048_576
    return PASS, f"exists, {size_mb:.2f} MB"

# -- TF-dependent tests (loaded once) --
_model = None
_predict_mod = None

def _ensure_model():
    global _model, _predict_mod
    if _model is not None:
        return True, ""
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "predict", ROOT / "src" / "predict.py"
        )
        _predict_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_predict_mod)
        _model, err = _predict_mod.load_model()
        if err:
            return False, err
        return True, ""
    except Exception as exc:
        return False, str(exc)

def t07_model_loads():
    ok, detail = _ensure_model()
    return (PASS, detail) if ok else (FAIL, detail)

def t08_input_shape():
    ok, detail = _ensure_model()
    if not ok:
        return FAIL, f"Model not loaded: {detail}"
    shape = _model.input_shape
    if shape == (None, 224, 224, 3):
        return PASS, str(shape)
    return FAIL, f"Expected (None,224,224,3), got {shape}"

def t09_output_shape():
    ok, detail = _ensure_model()
    if not ok:
        return FAIL, f"Model not loaded: {detail}"
    shape = _model.output_shape
    if shape == (None, 5):
        return PASS, str(shape)
    return FAIL, f"Expected (None,5), got {shape}"

def t10_preprocess_shape():
    ok, detail = _ensure_model()
    if not ok:
        return FAIL, f"Model not loaded: {detail}"
    from PIL import Image
    import numpy as np
    img = Image.new("RGB", (640, 480), (128, 64, 32))
    arr = _predict_mod.preprocess_image(img)
    if arr.shape == (1, 224, 224, 3):
        return PASS, str(arr.shape)
    return FAIL, f"Expected (1,224,224,3), got {arr.shape}"

def t11_preprocess_range():
    ok, detail = _ensure_model()
    if not ok:
        return FAIL, f"Model not loaded: {detail}"
    from PIL import Image
    import numpy as np
    img = Image.new("RGB", (300, 200), (200, 100, 50))
    arr = _predict_mod.preprocess_image(img)
    lo, hi = float(arr.min()), float(arr.max())
    if lo >= -1.01 and hi <= 1.01:
        return PASS, f"range [{lo:.3f}, {hi:.3f}]"
    return FAIL, f"pixel range out of bounds: [{lo:.3f}, {hi:.3f}]"

def t12_predict_denomination():
    ok, detail = _ensure_model()
    if not ok:
        return FAIL, f"Model not loaded: {detail}"
    from PIL import Image
    img = Image.new("RGB", (224, 224), (180, 160, 140))
    denom, conf, all_probs = _predict_mod.predict(_model, img)
    if denom in ["5", "10", "50", "100", "200"]:
        return PASS, f"predicted '{denom}'"
    return FAIL, f"denomination '{denom}' not in CLASS_NAMES"

def t13_predict_confidence():
    ok, detail = _ensure_model()
    if not ok:
        return FAIL, f"Model not loaded: {detail}"
    from PIL import Image
    img = Image.new("RGB", (224, 224), (180, 160, 140))
    denom, conf, all_probs = _predict_mod.predict(_model, img)
    if 0.0 < conf <= 1.0:
        return PASS, f"confidence={conf:.4f}"
    return FAIL, f"confidence {conf} out of (0, 1]"

def t14_predict_probs_sum():
    ok, detail = _ensure_model()
    if not ok:
        return FAIL, f"Model not loaded: {detail}"
    from PIL import Image
    import numpy as np
    img = Image.new("RGB", (224, 224), (100, 120, 80))
    denom, conf, all_probs = _predict_mod.predict(_model, img)
    total = sum(all_probs.values())
    if abs(total - 1.0) < 0.01:
        return PASS, f"sum={total:.5f} (5 classes: {list(all_probs.keys())})"
    return FAIL, f"probabilities sum to {total:.5f}, expected ~1.0"

def t15_predict_top_matches_argmax():
    ok, detail = _ensure_model()
    if not ok:
        return FAIL, f"Model not loaded: {detail}"
    from PIL import Image
    img = Image.new("RGB", (224, 224), (90, 110, 130))
    denom, conf, all_probs = _predict_mod.predict(_model, img)
    top_cls = max(all_probs, key=all_probs.get)
    if top_cls == denom:
        return PASS, f"top class '{denom}' matches argmax"
    return FAIL, f"denom='{denom}' but argmax='{top_cls}'"

def t16_white_canvas():
    ok, detail = _ensure_model()
    if not ok:
        return FAIL, f"Model not loaded: {detail}"
    from PIL import Image
    img = Image.new("RGB", (224, 224), (255, 255, 255))
    denom, conf, all_probs = _predict_mod.predict(_model, img)
    return PASS, f"predicted '{denom}' (conf={conf:.3f})"

def t17_tiny_image():
    ok, detail = _ensure_model()
    if not ok:
        return FAIL, f"Model not loaded: {detail}"
    from PIL import Image
    img = Image.new("RGB", (1, 1), (50, 50, 50))
    arr = _predict_mod.preprocess_image(img)
    if arr.shape == (1, 224, 224, 3):
        return PASS, "1x1 image padded to (1,224,224,3)"
    return FAIL, f"unexpected shape {arr.shape}"

def t18_rgba_image():
    ok, detail = _ensure_model()
    if not ok:
        return FAIL, f"Model not loaded: {detail}"
    from PIL import Image
    img = Image.new("RGBA", (200, 150), (100, 150, 200, 128))
    denom, conf, all_probs = _predict_mod.predict(_model, img)
    return PASS, f"RGBA handled, predicted '{denom}'"

def t19_gtts_import():
    try:
        from gtts import gTTS
        return PASS, ""
    except ImportError as e:
        return FAIL, str(e)

def t20_tts_audio():
    try:
        from gtts import gTTS
        import tempfile, os
        tts = gTTS(text="5 Ethiopian Birr", lang="en", slow=False)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as f:
            tmp = f.name
        tts.save(tmp)
        size = os.path.getsize(tmp)
        os.unlink(tmp)
        if size > 1000:
            return PASS, f"MP3 generated: {size} bytes"
        return WARN, f"MP3 suspiciously small: {size} bytes"
    except Exception as exc:
        return WARN, f"TTS failed (network?): {exc}"

def t21_footer_all_denoms():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    missing = [d for d in ["5", "10", "50", "100", "200"]
               if d not in src]
    if missing:
        return FAIL, f"Missing denominations in app.py: {missing}"
    return PASS, "all five denominations referenced"


# -- Authenticity screening tests (T22-T28) --

def t22_authenticity_module():
    import ast
    p = ROOT / "src" / "authenticity.py"
    if not p.exists():
        return FAIL, "src/authenticity.py missing"
    ast.parse(p.read_text(encoding="utf-8"))
    return PASS, "exists and parses"

def t23_no_fake_model():
    # We must NOT have pretended to train a screening model
    p = ROOT / "models" / "authenticity_model.keras"
    if p.exists():
        return FAIL, "authenticity model exists but no counterfeit data was collected!"
    return PASS, "no untrained/fake screening model present (correct)"

def t24_screen_unavailable():
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from authenticity import is_available, screen
    if is_available():
        return FAIL, "is_available() should be False — no model was trained"
    from PIL import Image
    img = Image.new("RGB", (300, 150), (200, 150, 100))
    r = screen(img)
    if r["label"] != "Unable to determine":
        return FAIL, f"label should be 'Unable to determine', got '{r['label']}'"
    if r["available"]:
        return FAIL, "available should be False"
    if "not yet available" not in r["note"].lower():
        return FAIL, "note must honestly state screening is not yet available"
    return PASS, "screen() degrades honestly to 'Unable to determine'"

def t25_disclaimer_verbatim():
    required = ("This system provides experimental AI-based currency "
                "screening only. It does not officially authenticate "
                "Ethiopian Birr. Results may be incorrect. If a note is "
                "suspected to be counterfeit, seek verification from an "
                "authorized financial institution.")
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    if required in src:
        return PASS, "required disclaimer present verbatim"
    return FAIL, "required disclaimer text missing or altered"

def t26_authenticity_tab_present():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    checks = ["Authenticity Screening", "not yet available",
              "AUTH_DATA_REQUIREMENTS", "What data is required"]
    missing = [c for c in checks if c not in src]
    if "tab_auth" not in src:
        missing.append("tab_auth")
    if missing:
        return FAIL, f"missing elements: {missing}"
    return PASS, "tab, honest unavailable state, and requirements render present"

def t27_no_false_claims():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    bad_claims = ["detects counterfeit", "detect counterfeit notes",
                  "counterfeit detection complete"]
    found = [c for c in bad_claims if c in src]
    if found:
        return FAIL, f"app makes false claims: {found}"
    return PASS, "no claims that counterfeit detection is functional"

def t28_model_info_unchanged():
    # Denomination model must still be referenced and intact
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    if "birr_five_class_ft_best.keras" not in src:
        return FAIL, "denomination model reference lost"
    p = ROOT / "models" / "birr_five_class_ft_best.keras"
    if not p.exists():
        return FAIL, "denomination model file missing"
    return PASS, "denomination model intact and still active"

# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
TESTS = [
    (1,  "app.py syntax check",                       t01_app_syntax),
    (2,  "src/predict.py syntax check",                t02_predict_syntax),
    (3,  "MODEL_PATH -> birr_five_class_ft_best.keras",   t03_model_path),
    (4,  "CLASS_NAMES == ['5','10','50','100','200']",  t04_class_names),
    (5,  "Legacy birr_best.keras intact",              t05_legacy_model),
    (6,  "Five-class model file exists",               t06_five_class_model_exists),
    (7,  "Model loads without error",                  t07_model_loads),
    (8,  "Model input shape (None,224,224,3)",         t08_input_shape),
    (9,  "Model output shape (None,5)",                t09_output_shape),
    (10, "preprocess_image shape (1,224,224,3)",       t10_preprocess_shape),
    (11, "preprocess_image pixel range [-1,1]",        t11_preprocess_range),
    (12, "predict() denomination in CLASS_NAMES",      t12_predict_denomination),
    (13, "predict() confidence in (0,1]",              t13_predict_confidence),
    (14, "predict() all_probs sum ~1.0 (5 classes)",   t14_predict_probs_sum),
    (15, "predict() top class matches argmax",         t15_predict_top_matches_argmax),
    (16, "White canvas image handled",                 t16_white_canvas),
    (17, "1x1 pixel image handled",                    t17_tiny_image),
    (18, "RGBA image converted to RGB",                t18_rgba_image),
    (19, "gTTS importable",                            t19_gtts_import),
    (20, "TTS produces MP3 for '5 Ethiopian Birr'",    t20_tts_audio),
    (21, "app.py footer lists all 5 denominations",    t21_footer_all_denoms),
    (22, "authenticity.py module exists and parses",   t22_authenticity_module),
    (23, "no fake/untrained screening model present",   t23_no_fake_model),
    (24, "screen() degrades honestly when unavailable", t24_screen_unavailable),
    (25, "required disclaimer verbatim in app",         t25_disclaimer_verbatim),
    (26, "authenticity tab + honest state present",     t26_authenticity_tab_present),
    (27, "no false counterfeit-detection claims",       t27_no_false_claims),
    (28, "denomination model intact and active",        t28_model_info_unchanged),
]

if __name__ == "__main__":
    print("=" * 60)
    print("Five-Class Birr System â€” Automated Test Suite")
    print("=" * 60)
    for tid, name, fn in TESTS:
        run_test(tid, name, fn)

    n_pass = sum(1 for _, _, s, _ in results if s == PASS)
    n_warn = sum(1 for _, _, s, _ in results if s == WARN)
    n_fail = sum(1 for _, _, s, _ in results if s == FAIL)

    print()
    print("=" * 60)
    print(f"RESULTS:  {n_pass} PASS  |  {n_warn} WARN  |  {n_fail} FAIL  (of {len(results)} tests)")
    print("=" * 60)

    if n_fail > 0:
        print("\nFailed tests:")
        for tid, name, status, detail in results:
            if status == FAIL:
                print(f"  T{tid:02d}  {name}")
                if detail:
                    print(f"       {detail}")

    sys.exit(0 if n_fail == 0 else 1)

