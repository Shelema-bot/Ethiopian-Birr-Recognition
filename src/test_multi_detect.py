"""
test_multi_detect.py — verify pipeline on multi-note test images.
Run from project root: python src/test_multi_detect.py
"""
import os, sys, pathlib
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
sys.path.insert(0, "src")

from multi_detect import detect_and_classify, is_yolo_available, CLASS_NAMES
from PIL import Image

TEST_IMGS  = pathlib.Path("dataset/detection/images/test")
TEST_LBLS  = pathlib.Path("dataset/detection/labels/test")

print("YOLO available:", is_yolo_available())
print()

# Find images with 2+ label lines (multi-note scenes)
multi = []
for lbl in sorted(TEST_LBLS.glob("*.txt")):
    lines = [l for l in lbl.read_text().strip().splitlines() if l.strip()]
    if len(lines) >= 2:
        candidates = list(TEST_IMGS.glob(lbl.stem + ".*"))
        if candidates:
            multi.append((candidates[0], lines))
    if len(multi) >= 5:
        break

print(f"Found {len(multi)} multi-note test images to test\n")

n_pass = n_fail = 0
for img_path, lbl_lines in multi:
    # Ground truth count
    gt_classes = [CLASS_NAMES[int(l.split()[0])] for l in lbl_lines]
    gt_count   = len(gt_classes)

    img = Image.open(img_path).convert("RGB")
    res = detect_and_classify(img)

    if res.error:
        print(f"ERROR on {img_path.name}: {res.error}")
        n_fail += 1
        continue

    detected = res.total_notes
    status   = "PASS" if detected >= 1 else "MISS"  # at least 1 note found
    if detected >= 1:
        n_pass += 1
    else:
        n_fail += 1

    print(f"[{status}] {img_path.name}")
    print(f"  GT: {gt_count} notes ({gt_classes})")
    print(f"  Detected: {detected} notes, total={res.total_amount} Birr")
    for d in CLASS_NAMES:
        c = res.counts.get(d, 0)
        if c > 0:
            print(f"    {d} Birr x{c} = {res.subtotals[d]} Birr")
    print()

print(f"Results: {n_pass} PASS / {n_fail} FAIL out of {len(multi)}")

# Also test a single-note image to confirm it works
single = next(TEST_IMGS.glob("*.jpg"), None)
if single:
    img = Image.open(single).convert("RGB")
    res = detect_and_classify(img)
    print(f"\nSingle image test ({single.name}):")
    print(f"  Detected {res.total_notes} notes, {res.total_amount} Birr"
          f"  {'OK' if not res.error else 'ERROR'}")
