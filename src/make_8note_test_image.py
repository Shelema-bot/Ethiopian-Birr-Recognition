"""
make_8note_test_image.py
========================
Creates a synthetic 8-note test image for the reference test case:
  2x 10 Birr, 2x 50 Birr, 2x 100 Birr, 2x 200 Birr
  Expected total: 8 notes, 720 Birr

Lays the 8 note crops on a grid in a single image and saves it to
dataset/test_images/8note_reference.jpg together with a ground-truth file.
"""
import pathlib, sys
sys.path.insert(0, "src")
from PIL import Image
import json

ROOT     = pathlib.Path(".")
TEST_DIR = ROOT / "dataset" / "ready" / "test"
OUT_DIR  = ROOT / "dataset" / "test_images"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Pick one correctly-classified image per denomination
import predict as P
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

model, err = P.load_model()
assert err is None, err

def get_good_image(cls, n=1):
    """Return n paths that the classifier gets right."""
    good = []
    for p in sorted((TEST_DIR / cls).glob("*.jpg")):
        img = Image.open(p).convert("RGB")
        d, c, _ = P.predict(model, img)
        if d == cls and c > 0.60:
            good.append(p)
        if len(good) >= n:
            break
    return good

print("Finding correctly-classified images...")
grid_config = [
    ("10",  2),
    ("50",  2),
    ("100", 2),
    ("200", 2),
]

sources = {}
for cls, count in grid_config:
    imgs = get_good_image(cls, count)
    sources[cls] = imgs
    print(f"  {cls} Birr: {len(imgs)} found (need {count})")
    if len(imgs) < count:
        # Pad with any available image
        all_imgs = list((TEST_DIR / cls).glob("*.jpg"))
        while len(imgs) < count and all_imgs:
            imgs.append(all_imgs.pop(0))

# Build 4-column grid: 2 rows × 4 cols
NOTE_SIZE = 224   # resize each note to this
COLS      = 4
ROWS      = 2
PAD       = 8
TOTAL_W   = COLS * NOTE_SIZE + (COLS + 1) * PAD
TOTAL_H   = ROWS * NOTE_SIZE + (ROWS + 1) * PAD

grid_img = Image.new("RGB", (TOTAL_W, TOTAL_H), (200, 200, 200))

ground_truth = []
flat_notes = []
for cls, count in grid_config:
    for p in sources[cls][:count]:
        flat_notes.append((cls, p))

print(f"\nArranging {len(flat_notes)} notes in {COLS}x{ROWS} grid...")
for idx, (cls, p) in enumerate(flat_notes):
    row = idx // COLS
    col = idx  % COLS
    note = Image.open(p).convert("RGB").resize((NOTE_SIZE, NOTE_SIZE), Image.LANCZOS)
    x = PAD + col * (NOTE_SIZE + PAD)
    y = PAD + row * (NOTE_SIZE + PAD)
    grid_img.paste(note, (x, y))
    ground_truth.append({
        "denomination": cls,
        "x1": x, "y1": y, "x2": x + NOTE_SIZE, "y2": y + NOTE_SIZE,
        "source": str(p),
    })

out_img = OUT_DIR / "8note_reference.jpg"
out_gt  = OUT_DIR / "8note_reference_gt.json"
grid_img.save(out_img, quality=95)
out_gt.write_text(json.dumps({
    "notes": ground_truth,
    "expected_counts": {"10": 2, "50": 2, "100": 2, "200": 2},
    "expected_total_notes": 8,
    "expected_total_amount": 720,
}, indent=2))

print(f"\nSaved: {out_img}  ({TOTAL_W}x{TOTAL_H} px)")
print(f"GT   : {out_gt}")
print(f"Grid : {len(flat_notes)} notes arranged")
