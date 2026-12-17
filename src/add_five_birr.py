"""
add_five_birr.py
================
Extracts 5 Birr banknote crops from the original annotation ZIPs,
splits them into train / validation / test sets (preserving the
group-by-source-photo methodology used for the other four classes),
and preprocesses them into the dataset/ready/ folder.

This script ONLY adds the new '5' class.
It does NOT touch any existing data in dataset/raw/, dataset/split/,
or dataset/ready/ for the other four denominations.

Run from the project root:
    python src/add_five_birr.py
"""

import zipfile
import xml.etree.ElementTree as ET
import shutil
import re
import pathlib

from collections import Counter
from io import BytesIO

from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DOWNLOADS  = pathlib.Path.home() / "Downloads"
XML_ZIP    = DOWNLOADS / "CV.zip"
IMAGE_ZIP  = DOWNLOADS / "cvobject.zip"

PROJECT    = pathlib.Path(__file__).resolve().parent.parent
RAW_OUT    = PROJECT / "dataset" / "raw"   / "5"
SPLIT_OUT  = PROJECT / "dataset" / "split"
READY_OUT  = PROJECT / "dataset" / "ready"

IMG_SIZE   = 224
LABEL      = "5"

# ---------------------------------------------------------------------------
# STEP A — Extract 5 Birr crops into dataset/raw/5/
# ---------------------------------------------------------------------------
def extract_five_birr():
    print("=" * 60)
    print("STEP A: Extracting 5 Birr crops from ZIP archives")
    print("=" * 60)

    if not XML_ZIP.exists():
        raise FileNotFoundError(f"Annotation ZIP not found: {XML_ZIP}")
    if not IMAGE_ZIP.exists():
        raise FileNotFoundError(f"Image ZIP not found: {IMAGE_ZIP}")

    RAW_OUT.mkdir(parents=True, exist_ok=True)

    # Safety: if already populated, skip
    existing = list(RAW_OUT.glob("*_object_*.jpg"))
    if existing:
        print(f"  dataset/raw/5/ already has {len(existing)} images. Skipping extraction.")
        return len(existing)

    saved   = 0
    skipped = Counter()

    with zipfile.ZipFile(XML_ZIP) as xml_arc, \
         zipfile.ZipFile(IMAGE_ZIP) as img_arc:

        image_index = {
            pathlib.Path(n).name: n
            for n in img_arc.namelist()
            if n.lower().endswith((".jpg", ".jpeg", ".png"))
        }

        xml_files = [n for n in xml_arc.namelist() if n.lower().endswith(".xml")]
        print(f"  Scanning {len(xml_files)} XML files...")

        for xml_name in xml_files:
            try:
                root_el  = ET.fromstring(xml_arc.read(xml_name))
                filename = root_el.findtext("filename")
                if not filename:
                    skipped["no_filename"] += 1
                    continue

                img_name   = pathlib.Path(filename).name
                img_member = image_index.get(img_name)
                if img_member is None:
                    skipped["image_missing"] += 1
                    continue

                # Only process objects labelled "5"
                objects = [o for o in root_el.findall("object")
                           if o.findtext("name", "").strip() == LABEL]
                if not objects:
                    continue

                # Load the source photograph once
                raw_bytes = img_arc.read(img_member)
                with Image.open(BytesIO(raw_bytes)) as pil:
                    source_img = pil.convert("RGB")

                for idx, obj in enumerate(objects, start=1):
                    box = obj.find("bndbox")
                    if box is None:
                        skipped["no_bndbox"] += 1
                        continue
                    try:
                        xmin = int(box.findtext("xmin"))
                        ymin = int(box.findtext("ymin"))
                        xmax = int(box.findtext("xmax"))
                        ymax = int(box.findtext("ymax"))
                    except (TypeError, ValueError):
                        skipped["bad_coords"] += 1
                        continue

                    if (xmin < 0 or ymin < 0
                            or xmax > source_img.width
                            or ymax > source_img.height
                            or xmax <= xmin or ymax <= ymin):
                        skipped["invalid_box"] += 1
                        continue

                    cropped   = source_img.crop((xmin, ymin, xmax, ymax))
                    stem      = pathlib.Path(img_name).stem
                    out_name  = f"{stem}_object_{idx}.jpg"
                    out_path  = RAW_OUT / out_name
                    cropped.save(out_path, quality=95)
                    saved += 1

            except Exception as exc:
                skipped["parse_error"] += 1

    print(f"  Saved : {saved} 5 Birr crops  →  {RAW_OUT}")
    if skipped:
        print(f"  Skipped: {dict(skipped)}")
    return saved


# ---------------------------------------------------------------------------
# STEP B — Split 5 Birr raw images into train / validation / test
#          (group-by-source-photo, same ratios as split_dataset.py: 70/15/15)
# ---------------------------------------------------------------------------
def split_five_birr():
    print()
    print("=" * 60)
    print("STEP B: Splitting 5 Birr into train / validation / test")
    print("=" * 60)

    # Safety: if already split, skip
    already = sum(
        len(list((SPLIT_OUT / sp / "5").glob("*.jpg")))
        for sp in ("train", "validation", "test")
        if (SPLIT_OUT / sp / "5").exists()
    )
    if already > 0:
        print(f"  dataset/split/5/ already has {already} images. Skipping split.")
        return

    records = []
    for img_path in sorted(RAW_OUT.glob("*_object_*.jpg")):
        # Group key = source photograph (strip _object_N suffix)
        group = re.sub(r"_object_\d+$", "", img_path.stem)
        records.append({"path": img_path, "group": group})

    if not records:
        raise RuntimeError("No 5 Birr crops found in dataset/raw/5/ — run extraction first.")

    print(f"  Found {len(records)} crops from {len(set(r['group'] for r in records))} source photos.")

    groups = [r["group"] for r in records]

    # 70 % train, 30 % remaining
    spl1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, rem_idx = next(spl1.split(records, groups=groups))

    rem_records = [records[i] for i in rem_idx]
    rem_groups  = [groups[i]  for i in rem_idx]

    # 50/50 of remaining → validation and test (each ~15 %)
    spl2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_idx, test_idx = next(spl2.split(rem_records, groups=rem_groups))

    splits = {
        "train":      [records[i] for i in train_idx],
        "validation": [rem_records[i] for i in val_idx],
        "test":       [rem_records[i] for i in test_idx],
    }

    for split_name, recs in splits.items():
        dest_dir = SPLIT_OUT / split_name / "5"
        dest_dir.mkdir(parents=True, exist_ok=True)
        for rec in recs:
            shutil.copy2(rec["path"], dest_dir / rec["path"].name)
        print("  %-12s: %4d images -> %s" % (split_name, len(recs), dest_dir))

    total = sum(len(v) for v in splits.values())
    print("  Total split    : %d images" % total)


# ---------------------------------------------------------------------------
# STEP C — Preprocess 5 Birr split images into dataset/ready/
#          (same resize-to-fit + white-canvas logic as prepare_images.py)
# ---------------------------------------------------------------------------
def preprocess_five_birr():
    print()
    print("=" * 60)
    print("STEP C: Preprocessing 5 Birr into dataset/ready/")
    print("=" * 60)

    counts = Counter()
    errors = 0

    for split_name in ("train", "validation", "test"):
        src_dir  = SPLIT_OUT / split_name / "5"
        dest_dir = READY_OUT / split_name / "5"
        dest_dir.mkdir(parents=True, exist_ok=True)

        # Build set of already-processed filenames (resume support)
        done = {p.name for p in dest_dir.glob("*.jpg")}

        for img_path in sorted(src_dir.glob("*.jpg")):
            if img_path.name in done:
                counts[split_name] += 1
                continue
            try:
                with Image.open(img_path) as pil:
                    img = pil.convert("RGB")

                # Aspect-ratio-preserving resize (same as PIL thumbnail)
                img.thumbnail((IMG_SIZE, IMG_SIZE), Image.LANCZOS)

                # White canvas, banknote centred
                canvas = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (255, 255, 255))
                x_off  = (IMG_SIZE - img.width)  // 2
                y_off  = (IMG_SIZE - img.height) // 2
                canvas.paste(img, (x_off, y_off))

                out_path = dest_dir / img_path.name
                canvas.save(out_path, quality=95)
                counts[split_name] += 1

            except Exception as exc:
                print("  ERROR: %s: %s" % (img_path.name, exc))
                errors += 1

        print("  %-12s: %4d images -> %s" % (split_name, counts[split_name], dest_dir))

    print("  Total ready    : %d images  (errors: %d)" % (sum(counts.values()), errors))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print()
    print("add_five_birr.py - Adding 5 Birr class to the dataset")
    print()

    n_extracted = extract_five_birr()
    split_five_birr()
    preprocess_five_birr()

    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for split_name in ("train", "validation", "test"):
        path = READY_OUT / split_name / "5"
        n    = len(list(path.glob("*.jpg"))) if path.exists() else 0
        print("  ready/%s/5 : %d images" % (split_name, n))

    # Compare class balance
    print()
    print("CLASS BALANCE IN dataset/ready/train/")
    for cls in sorted(["5", "10", "50", "100", "200"]):
        p = READY_OUT / "train" / cls
        n = len(list(p.glob("*.jpg"))) if p.exists() else 0
        bar = "#" * (n // 20)
        print("  %5s Birr: %4d  %s" % (cls, n, bar))

    print()
    print("Done. Next step: run src/train_five_class.py")


if __name__ == "__main__":
    main()
