"""
prepare_detection_data.py
=========================
Extracts cvobject.zip (Images/ + XML/ folders), converts Pascal-VOC
annotations to YOLO label format, and splits into train/val/test.

YOLO label format per line:
    <class_id> <cx_norm> <cy_norm> <w_norm> <h_norm>

Class mapping (alphabetical — matches image_dataset_from_directory order):
    0=10  1=100  2=200  3=5  4=50

Output:
    dataset/detection/images/{train,val,test}/
    dataset/detection/labels/{train,val,test}/
    dataset/detection/data.yaml

Split: 80/10/10  (by image, random seed 42)

Run from project root:
    python src/prepare_detection_data.py
"""

import os, sys, zipfile, pathlib, shutil, random
import xml.etree.ElementTree as ET
from collections import Counter

ROOT = pathlib.Path(".")
ZIP  = pathlib.Path.home() / "Downloads" / "cvobject.zip"
OUT  = ROOT / "dataset" / "detection"
TMP  = ROOT / "dataset" / "detection_tmp"

CLASS_NAMES = ["10", "100", "200", "5", "50"]
CLASS_MAP   = {n: i for i, n in enumerate(CLASS_NAMES)}

SEED = 42; TRAIN_FRAC = 0.80; VAL_FRAC = 0.10

print("=" * 60)
print("Phase 1 — Prepare YOLO Detection Dataset")
print("=" * 60)

if not ZIP.exists():
    sys.exit(f"ERROR: {ZIP} not found")

# ── 1. Extract everything ────────────────────────────────────────────────────
if TMP.exists():
    shutil.rmtree(TMP)
TMP.mkdir(parents=True)

print(f"\nExtracting {ZIP.name} ...")
with zipfile.ZipFile(ZIP, "r") as zf:
    xml_e = [e for e in zf.namelist() if e.lower().endswith(".xml")]
    img_e = [e for e in zf.namelist() if e.lower().endswith((".jpg",".jpeg",".png"))]
    print(f"  XMLs : {len(xml_e)}")
    print(f"  Images: {len(img_e)}")
    zf.extractall(TMP)

# ── 2. Build image lookup: stem -> path (Images/ and XML/ are siblings) ───────
img_lookup = {}
for p in TMP.rglob("*"):
    if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
        img_lookup[p.stem.lower()] = p
print(f"Image lookup: {len(img_lookup)} entries")

all_xmls = list(TMP.rglob("*.xml"))
print(f"XML files   : {len(all_xmls)}")

# ── 3. Convert each XML → YOLO ────────────────────────────────────────────────
pairs = []
skip_no_img = skip_no_box = skip_bad_lbl = 0

for xml_path in all_xmls:
    try:
        root  = ET.parse(xml_path).getroot()
        fname = root.findtext("filename", "").strip()
        stem  = pathlib.Path(fname).stem.lower() if fname else xml_path.stem.lower()

        img_path = img_lookup.get(stem) or img_lookup.get(xml_path.stem.lower())
        if img_path is None:
            skip_no_img += 1
            continue

        iw = int(root.findtext("size/width", 0))
        ih = int(root.findtext("size/height", 0))
        if iw <= 0 or ih <= 0:
            skip_no_img += 1
            continue

        lines = []
        for obj in root.findall("object"):
            label = obj.findtext("name", "").strip()
            if label not in CLASS_MAP:
                skip_bad_lbl += 1
                continue
            bnd = obj.find("bndbox")
            if bnd is None:
                skip_no_box += 1
                continue
            try:
                xmin = max(0.0, float(bnd.findtext("xmin", 0)))
                ymin = max(0.0, float(bnd.findtext("ymin", 0)))
                xmax = min(float(iw), float(bnd.findtext("xmax", 0)))
                ymax = min(float(ih), float(bnd.findtext("ymax", 0)))
            except ValueError:
                skip_no_box += 1
                continue
            w = xmax - xmin; h = ymax - ymin
            if w <= 0 or h <= 0:
                skip_no_box += 1
                continue
            cx = (xmin + w/2) / iw
            cy = (ymin + h/2) / ih
            lines.append(f"{CLASS_MAP[label]} {cx:.6f} {cy:.6f} {w/iw:.6f} {h/ih:.6f}")

        if lines:
            pairs.append((img_path, lines))
        else:
            skip_no_box += 1

    except Exception:
        skip_no_img += 1

print(f"\nValid pairs  : {len(pairs)}")
print(f"Skip no-img  : {skip_no_img}")
print(f"Skip no-box  : {skip_no_box}")
print(f"Skip bad-lbl : {skip_bad_lbl}")

# ── 4. Split ─────────────────────────────────────────────────────────────────
random.seed(SEED)
random.shuffle(pairs)
n    = len(pairs)
n_tr = int(n * TRAIN_FRAC)
n_v  = int(n * VAL_FRAC)
splits = {
    "train": pairs[:n_tr],
    "val":   pairs[n_tr:n_tr+n_v],
    "test":  pairs[n_tr+n_v:],
}
for s, sp in splits.items():
    print(f"  {s:5s}: {len(sp)}")

# ── 5. Write to disk ──────────────────────────────────────────────────────────
if OUT.exists():
    shutil.rmtree(OUT)
for split in ("train", "val", "test"):
    (OUT / "images" / split).mkdir(parents=True)
    (OUT / "labels" / split).mkdir(parents=True)

for split, sp in splits.items():
    for img_src, lines in sp:
        shutil.copy2(img_src, OUT / "images" / split / img_src.name)
        (OUT / "labels" / split / (img_src.stem + ".txt")).write_text(
            "\n".join(lines) + "\n", encoding="utf-8")

# ── 6. data.yaml ─────────────────────────────────────────────────────────────
yaml = OUT / "data.yaml"
yaml.write_text(
    f"path: {OUT.resolve().as_posix()}\n"
    f"train: images/train\nval: images/val\ntest: images/test\n"
    f"nc: {len(CLASS_NAMES)}\nnames: {CLASS_NAMES}\n",
    encoding="utf-8"
)

# ── 7. Cleanup + verify ───────────────────────────────────────────────────────
shutil.rmtree(TMP)

print(f"\n{'='*60}")
print("VERIFY")
print(f"{'='*60}")
class_box_counts = Counter()
for split in ("train", "val", "test"):
    imgs = len(list((OUT/"images"/split).glob("*")))
    lbls = len(list((OUT/"labels"/split).glob("*.txt")))
    print(f"  {split:5s}: {imgs} images  {lbls} labels  {'OK' if imgs==lbls else 'MISMATCH'}")

for lbl in (OUT/"labels"/"train").glob("*.txt"):
    for ln in lbl.read_text().strip().splitlines():
        class_box_counts[int(ln.split()[0])] += 1

total = sum(class_box_counts.values())
print(f"\n  Train boxes: {total}")
for i, name in enumerate(CLASS_NAMES):
    print(f"    {name:>4} Birr : {class_box_counts[i]}")

print(f"\n{'='*60}")
print("Phase 1 COMPLETE")
print(f"Dataset : {OUT.resolve()}")
print(f"Config  : {yaml.resolve()}")
print(f"{'='*60}")
