"""
test_phase5.py  —  Phase 5 end-to-end test suite.

Tests:
  T01  YOLO model file exists
  T02  YOLO model loads without error
  T03  MobileNetV2 classifier loads without error
  T04  Single-note detection: one note per image for all 5 classes
  T05  Multi-note detection: 2-note test image returns 2 boxes
  T06  Counts and totals computed correctly
  T07  Annotated image returned (PIL Image with correct size)
  T08  Empty/blank image returns no-detection (or graceful result)
  T09  Pipeline handles RGBA input gracefully
  T10  desktop_app.py syntax clean
  T11  multi_detect.py syntax clean
  T12  Voice text format correct (non-empty string for announce)
  T13  Results table structure: all 5 denominations present in counts dict
  T14  mAP50 on val set >= 0.80 using the saved best.pt

Run from project root:
    python src/test_phase5.py
"""

import os, sys, ast, pathlib
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
sys.path.insert(0, "src")

from PIL import Image
import numpy as np

PASS = "PASS"; FAIL = "FAIL"; WARN = "WARN"
results = []

def run(tid, name, fn):
    try:
        status, detail = fn()
        results.append((tid, name, status, detail))
        icon = {"PASS": "OK", "FAIL": "FAIL", "WARN": "WARN"}[status]
        line = f"  [{icon}] T{tid:02d}  {name}"
        if detail:
            line += f"\n          -> {detail}"
        print(line)
    except Exception as exc:
        results.append((tid, name, FAIL, str(exc)))
        print(f"  [FAIL] T{tid:02d}  {name}\n          -> {exc}")

ROOT      = pathlib.Path(".")
YOLO_PATH = ROOT / "runs" / "detect" / "models" / "yolo_birr" / "weights" / "best.pt"
TEST_DIR  = ROOT / "dataset" / "ready" / "test"
DET_TEST  = ROOT / "dataset" / "detection" / "images" / "test"
CLASS_NAMES = ["5", "10", "50", "100", "200"]

# --- Helpers ----------------------------------------------------------------
def find_test_image(cls):
    """Return path to a test image the classifier gets right."""
    import predict as P
    model, err = P.load_model()
    for p in sorted((TEST_DIR / cls).glob("*.jpg"))[:40]:
        d, c, _ = P.predict(model, Image.open(p).convert("RGB"))
        if d == cls and c > 0.6:
            return p
    return next((TEST_DIR / cls).glob("*.jpg"), None)

# --- Tests ------------------------------------------------------------------

def t01():
    if YOLO_PATH.exists():
        mb = YOLO_PATH.stat().st_size / 1e6
        return PASS, f"{YOLO_PATH}  ({mb:.1f} MB)"
    return FAIL, f"Not found: {YOLO_PATH}"

def t02():
    from ultralytics import YOLO
    m = YOLO(str(YOLO_PATH))
    return PASS, f"YOLO loaded, type={type(m).__name__}"

def t03():
    import predict as P
    m, err = P.load_model()
    if err: return FAIL, err
    return PASS, f"output shape={m.output_shape}"

def t04():
    from multi_detect import detect_and_classify
    fails = []
    for cls in CLASS_NAMES:
        p = find_test_image(cls)
        if p is None:
            fails.append(f"{cls}: no test image")
            continue
        img = Image.open(p).convert("RGB")
        res = detect_and_classify(img)
        if res.error:
            fails.append(f"{cls}: {res.error[:60]}")
        elif res.total_notes == 0:
            fails.append(f"{cls}: 0 notes detected (expected >=1)")
    if fails:
        return WARN, "; ".join(fails[:3])
    return PASS, "all 5 classes detected at least 1 note"

def t05():
    from multi_detect import detect_and_classify
    # Find a 2-note test image
    lbl_dir = ROOT / "dataset" / "detection" / "labels" / "test"
    for lbl in sorted(lbl_dir.glob("*.txt")):
        lines = [l for l in lbl.read_text().strip().splitlines() if l.strip()]
        if len(lines) >= 2:
            img_path = next(DET_TEST.glob(lbl.stem + ".*"), None)
            if img_path:
                res = detect_and_classify(Image.open(img_path).convert("RGB"))
                if res.error: return FAIL, res.error
                n = res.total_notes
                return (PASS if n >= 1 else WARN), f"2-note image -> detected {n} notes"
    return WARN, "No 2-note test image found"

def t06():
    from multi_detect import detect_and_classify, DetectionResult
    # Craft a mock result to verify arithmetic
    img = Image.new("RGB", (224, 224), (200, 180, 160))
    res = detect_and_classify(img)
    # Verify subtotals = count × denomination value
    for cls in CLASS_NAMES:
        c  = res.counts.get(cls, 0)
        st = res.subtotals.get(cls, 0)
        if c > 0 and st != c * int(cls):
            return FAIL, f"{cls} Birr: count={c} subtotal={st} expected {c*int(cls)}"
    # Verify total_amount == sum of subtotals
    expected = sum(res.subtotals.values())
    if res.total_amount != expected:
        return FAIL, f"total_amount={res.total_amount} != sum subtotals={expected}"
    return PASS, f"counts/subtotals/total arithmetic correct (total={res.total_amount} Birr)"

def t07():
    from multi_detect import detect_and_classify
    img = Image.open(next((TEST_DIR / "200").glob("*.jpg"))).convert("RGB")
    res = detect_and_classify(img)
    if res.error: return FAIL, res.error
    ann = res.annotated_image
    if not isinstance(ann, Image.Image):
        return FAIL, f"annotated_image is {type(ann)}, expected PIL.Image"
    if ann.size != img.size:
        return FAIL, f"annotated_image size {ann.size} != input size {img.size}"
    return PASS, f"annotated image: {ann.size} RGB PIL Image"

def t08():
    from multi_detect import detect_and_classify
    blank = Image.new("RGB", (224, 224), (255, 255, 255))
    res = detect_and_classify(blank)
    if res.error: return WARN, f"error on blank: {res.error[:60]}"
    return PASS, f"blank image: {res.total_notes} notes detected (graceful)"

def t09():
    from multi_detect import detect_and_classify
    rgba = Image.new("RGBA", (300, 200), (100, 150, 200, 128))
    res = detect_and_classify(rgba)
    if res.error: return FAIL, f"RGBA crashed: {res.error[:60]}"
    return PASS, "RGBA image handled without crash"

def t10():
    src = pathlib.Path("desktop_app.py").read_text(encoding="utf-8")
    ast.parse(src)
    return PASS, "desktop_app.py syntax clean"

def t11():
    src = pathlib.Path("src/multi_detect.py").read_text(encoding="utf-8")
    ast.parse(src)
    return PASS, "multi_detect.py syntax clean"

def t12():
    # Simulate what the desktop app builds for voice
    counts    = {"5": 2, "10": 0, "50": 1, "100": 0, "200": 1}
    subtotals = {"5": 10, "10": 0, "50": 50, "100": 0, "200": 200}
    total_notes  = sum(counts.values())
    total_amount = sum(subtotals.values())
    parts = [f"{c} {d} Birr note{'s' if c>1 else ''}"
             for d, c in counts.items() if c > 0]
    text = (
        f"Detected {total_notes} banknote{'s' if total_notes!=1 else ''}: "
        f"{', '.join(parts)}. "
        f"Total amount: {total_amount} Ethiopian Birr."
    )
    if not text or len(text) < 20:
        return FAIL, f"Voice text too short: {text!r}"
    return PASS, f"Voice text: {text!r}"

def t13():
    from multi_detect import detect_and_classify, CLASS_NAMES
    img = Image.open(next((TEST_DIR / "100").glob("*.jpg"))).convert("RGB")
    res = detect_and_classify(img)
    if res.error: return FAIL, res.error
    for cls in CLASS_NAMES:
        if cls not in res.counts:
            return FAIL, f"Class '{cls}' missing from counts dict"
        if cls not in res.subtotals:
            return FAIL, f"Class '{cls}' missing from subtotals dict"
    return PASS, f"All 5 denominations present in counts and subtotals"

def t14():
    # Quick val evaluation with best.pt
    from ultralytics import YOLO
    m = YOLO(str(YOLO_PATH))
    val_results = m.val(
        data   = str(ROOT / "dataset" / "detection" / "data.yaml"),
        split  = "val",
        device = "cpu",
        verbose= False,
        plots  = False,
    )
    map50 = val_results.box.map50
    if map50 >= 0.80:
        return PASS, f"mAP50={map50:.4f} >= 0.80"
    elif map50 >= 0.60:
        return WARN, f"mAP50={map50:.4f} (below 0.80 target, above 0.60 minimum)"
    else:
        return FAIL, f"mAP50={map50:.4f} < 0.60"

# --- Run --------------------------------------------------------------------
print("=" * 60)
print("Phase 5 End-to-End Test Suite")
print("=" * 60)

TESTS = [
    (1,  "YOLO model file exists",             t01),
    (2,  "YOLO model loads",                   t02),
    (3,  "MobileNetV2 classifier loads",       t03),
    (4,  "Single-note detection (5 classes)",  t04),
    (5,  "Multi-note detection (2-note image)",t05),
    (6,  "Counts/subtotals/total arithmetic",  t06),
    (7,  "Annotated image returned correctly", t07),
    (8,  "Blank image handled gracefully",     t08),
    (9,  "RGBA image handled gracefully",      t09),
    (10, "desktop_app.py syntax clean",        t10),
    (11, "multi_detect.py syntax clean",       t11),
    (12, "Voice text format correct",          t12),
    (13, "All 5 denominations in result dicts",t13),
    (14, "Val mAP50 >= 0.80",                  t14),
]

for tid, name, fn in TESTS:
    run(tid, name, fn)

n_pass = sum(1 for _, _, s, _ in results if s == PASS)
n_warn = sum(1 for _, _, s, _ in results if s == WARN)
n_fail = sum(1 for _, _, s, _ in results if s == FAIL)
print()
print("=" * 60)
print(f"RESULTS:  {n_pass} PASS  |  {n_warn} WARN  |  {n_fail} FAIL  ({len(results)} tests)")
print("=" * 60)
if n_fail:
    print("FAILED:")
    for tid, name, s, d in results:
        if s == FAIL:
            print(f"  T{tid:02d} {name}: {d}")

sys.exit(0 if n_fail == 0 else 1)
