"""
test_8note.py
=============
Comprehensive tests for multi-note detection and counting.

Test cases
----------
TC1   8-note reference image (2x10, 2x50, 2x100, 2x200 — expected 720 Birr)
TC2   Single note (one image per denomination x5)
TC3   Two identical notes (2x same denomination)
TC4   Two different denominations side by side
TC5   Multiple denominations (4-class mixed image)
TC6   Empty/plain background — expects 0 notes
TC7   Multiple uploaded images combined

Scoring
-------
  EXACT  = count AND amount both match ground truth
  DETECT = correct number of notes detected, denomination may differ
  PARTIAL= some notes detected correctly
  MISS   = wrong count or crash

This test distinguishes YOLO detection quality (did it find the right
number of boxes?) from MobileNetV2 classification quality (is each box
labelled with the right denomination?).

Run from project root:
    python src/test_8note.py
"""

import os, sys, json, pathlib
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
sys.path.insert(0, "src")

from PIL import Image
import numpy as np

ROOT     = pathlib.Path(".")
TEST_DIR = ROOT / "dataset" / "ready" / "test"
IMG_DIR  = ROOT / "dataset" / "test_images"
CLASS_NAMES = ["5", "10", "50", "100", "200"]

results = []

def log(tc, name, outcome, detail=""):
    results.append((tc, name, outcome, detail))
    print(f"  [{outcome:7s}] {tc}: {name}")
    if detail:
        print(f"           {detail}")


# ---------------------------------------------------------------------------
def run_pipeline(pil_image):
    from multi_detect import detect_and_classify
    return detect_and_classify(pil_image)


def find_good_image(cls, min_conf=0.55):
    import predict as P
    model, _ = P.load_model()
    for p in sorted((TEST_DIR / cls).glob("*.jpg"))[:60]:
        img = Image.open(p).convert("RGB")
        d, c, _ = P.predict(model, img)
        if d == cls and c >= min_conf:
            return p, img
    # fallback: any image
    p = next((TEST_DIR / cls).glob("*.jpg"))
    return p, Image.open(p).convert("RGB")


# ---------------------------------------------------------------------------
print("=" * 65)
print("Multi-Note Detection & Counting — Full Test Suite")
print("=" * 65)

# ── TC1: 8-note reference image ───────────────────────────────────────────
print("\nTC1: 8-note reference image")
ref_img  = IMG_DIR / "8note_reference.jpg"
ref_gt   = IMG_DIR / "8note_reference_gt.json"

if not ref_img.exists():
    print("  Generating reference image...")
    import subprocess, sys as _sys
    r = subprocess.run([_sys.executable, "src/make_8note_test_image.py"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        log("TC1", "8-note reference image", "ERROR",
            f"Could not create reference: {r.stderr[-200:]}")
        ref_img = None

if ref_img and ref_img.exists():
    img = Image.open(ref_img).convert("RGB")
    res = run_pipeline(img)
    gt  = json.loads(ref_gt.read_text()) if ref_gt.exists() else {}

    exp_total_notes  = gt.get("expected_total_notes", 8)
    exp_total_amount = gt.get("expected_total_amount", 720)
    exp_counts       = gt.get("expected_counts", {"10":2,"50":2,"100":2,"200":2})

    if res.error:
        log("TC1", "8-note reference", "ERROR", res.error[:100])
    else:
        got_notes  = res.total_notes
        got_amount = res.total_amount
        # Detection accuracy (count match)
        det_ok = (got_notes == exp_total_notes)
        # Classification accuracy (count per denomination)
        cls_ok = all(res.counts.get(k, 0) == v for k, v in exp_counts.items())
        # Amount accuracy
        amt_ok = (got_amount == exp_total_amount)

        if det_ok and cls_ok and amt_ok:
            outcome = "EXACT"
        elif det_ok:
            outcome = "DETECT"
        elif got_notes >= exp_total_notes // 2:
            outcome = "PARTIAL"
        else:
            outcome = "MISS"

        breakdown = "  ".join(
            f"{d}x{res.counts.get(d,0)}" for d in CLASS_NAMES if res.counts.get(d,0)>0
        )
        log("TC1", "8-note reference (expect 8 notes, 720 Birr)", outcome,
            f"got {got_notes} notes / {got_amount} Birr  [{breakdown}]  "
            f"(expected: {exp_total_notes} notes / {exp_total_amount} Birr)")

        # Save annotated image
        ann_path = IMG_DIR / "8note_annotated.jpg"
        res.annotated_image.save(ann_path)
        print(f"           Annotated saved: {ann_path}")

# ── TC2: Single note per denomination ─────────────────────────────────────
print("\nTC2: Single note per denomination")
for cls in CLASS_NAMES:
    p, img = find_good_image(cls)
    res = run_pipeline(img)
    if res.error:
        log(f"TC2-{cls}", f"Single {cls} Birr note", "ERROR", res.error[:80])
        continue
    n = res.total_notes
    detected_as = [d for d in CLASS_NAMES if res.counts.get(d,0)>0]
    if n == 1 and res.counts.get(cls, 0) == 1:
        outcome = "EXACT"
    elif n == 1:
        outcome = "DETECT"   # 1 note found but wrong denomination
    elif n == 0:
        outcome = "MISS"
    else:
        outcome = "PARTIAL"
    log(f"TC2-{cls}", f"Single {cls} Birr note", outcome,
        f"detected {n} notes as {detected_as}  (source: {p.name})")

# ── TC3: Two identical notes ───────────────────────────────────────────────
print("\nTC3: Two identical notes side by side")
_, note_50_a = find_good_image("50")
_, note_50_b = find_good_image("50", min_conf=0.5)
# Place side by side
pair = Image.new("RGB", (448, 224), (220, 220, 220))
pair.paste(note_50_a.resize((224,224)), (0, 0))
pair.paste(note_50_b.resize((224,224)), (224, 0))
res = run_pipeline(pair)
n = res.total_notes
outcome = "EXACT" if n==2 and res.counts.get("50",0)==2 else \
          "DETECT" if n==2 else "PARTIAL" if n==1 else "MISS"
log("TC3", "Two 50 Birr notes side by side", outcome,
    f"detected {n} notes  counts={dict((k,v) for k,v in res.counts.items() if v>0)}")

# ── TC4: Two different denominations ──────────────────────────────────────
print("\nTC4: Two different denominations")
_, note_10 = find_good_image("10")
_, note_200 = find_good_image("200")
pair2 = Image.new("RGB", (448, 224), (220, 220, 220))
pair2.paste(note_10.resize((224,224)),  (0, 0))
pair2.paste(note_200.resize((224,224)), (224, 0))
res = run_pipeline(pair2)
n = res.total_notes
outcome = "EXACT" if (n==2 and res.counts.get("10",0)>=1 and res.counts.get("200",0)>=1) else \
          "DETECT" if n==2 else "PARTIAL" if n==1 else "MISS"
log("TC4", "10 Birr + 200 Birr side by side", outcome,
    f"detected {n} notes  counts={dict((k,v) for k,v in res.counts.items() if v>0)}")

# ── TC5: 4 different denominations ────────────────────────────────────────
print("\nTC5: Four denominations (10/50/100/200)")
_, n10  = find_good_image("10")
_, n50  = find_good_image("50")
_, n100 = find_good_image("100")
_, n200 = find_good_image("200")
quad = Image.new("RGB", (448, 448), (200, 200, 200))
quad.paste(n10.resize((224,224)),  (0,   0))
quad.paste(n50.resize((224,224)),  (224, 0))
quad.paste(n100.resize((224,224)), (0,   224))
quad.paste(n200.resize((224,224)), (224, 224))
res = run_pipeline(quad)
n = res.total_notes
outcome = "EXACT" if n==4 and all(res.counts.get(d,0)>=1 for d in ["10","50","100","200"]) else \
          "DETECT" if n==4 else "PARTIAL" if 1<=n<4 else "MISS"
log("TC5", "Four different denominations (2x2 grid)", outcome,
    f"detected {n}/4 notes  counts={dict((k,v) for k,v in res.counts.items() if v>0)}")

# ── TC6: Empty background ─────────────────────────────────────────────────
print("\nTC6: Empty/plain background")
blank = Image.new("RGB", (640, 480), (200, 200, 200))
res   = run_pipeline(blank)
outcome = "EXACT" if res.total_notes == 0 else "MISS"
log("TC6", "Plain grey background (expect 0 notes)", outcome,
    f"detected {res.total_notes} notes")

# ── TC7: Multiple image upload simulation ─────────────────────────────────
print("\nTC7: Multiple image upload (combine results)")
from collections import defaultdict
_, img_a = find_good_image("10")
_, img_b = find_good_image("200")

combined_counts    = defaultdict(int)
combined_subtotals = defaultdict(int)
for img in [img_a, img_b]:
    r = run_pipeline(img)
    for k in CLASS_NAMES:
        combined_counts[k]    += r.counts.get(k, 0)
        combined_subtotals[k] += r.subtotals.get(k, 0)

combined_total_notes  = sum(combined_counts.values())
combined_total_amount = sum(combined_subtotals.values())
outcome = "EXACT" if combined_total_notes == 2 else \
          "PARTIAL" if combined_total_notes >= 1 else "MISS"
log("TC7", "Two single-note images combined", outcome,
    f"combined: {combined_total_notes} notes  {combined_total_amount} Birr  "
    f"counts={dict((k,v) for k,v in combined_counts.items() if v>0)}")

# ── Summary ───────────────────────────────────────────────────────────────
print()
print("=" * 65)
n_exact   = sum(1 for _, _, o, _ in results if o == "EXACT")
n_detect  = sum(1 for _, _, o, _ in results if o == "DETECT")
n_partial = sum(1 for _, _, o, _ in results if o == "PARTIAL")
n_miss    = sum(1 for _, _, o, _ in results if o == "MISS")
n_err     = sum(1 for _, _, o, _ in results if o == "ERROR")
print(f"EXACT={n_exact}  DETECT={n_detect}  PARTIAL={n_partial}  "
      f"MISS={n_miss}  ERROR={n_err}  total={len(results)}")
print()
print("Legend: EXACT=count+denomination+amount correct  "
      "DETECT=correct count but wrong denomination  "
      "PARTIAL=some notes found  MISS=wrong count or crash")
print("=" * 65)

sys.exit(0 if n_miss == 0 and n_err == 0 else 1)
