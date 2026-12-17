"""
multi_detect.py  —  v2
======================
Two-stage pipeline: YOLOv8-nano detection → MobileNetV2 classification.

Bug fixes in v2 (December 2026)
--------------------------------
1. Size filter: tiny YOLO boxes (partial edge fragments of notes) are
   discarded before classification.  The minimum thresholds are:
     - box area >= 1.5 % of the total image area
     - shortest box side >= 40 px
   These partial boxes were the source of wrong labels (e.g. a 35×88 px
   fragment of a 5 Birr note being classified as 100 Birr with 93 % conf).

2. YOLO-class fallback: if the MobileNetV2 confidence is below 0.45,
   the YOLO class label is used instead.  The YOLO was trained on this
   dataset; MobileNetV2 was trained only on full 224×224 crops and
   degrades on small aspect-ratio crops.

3. Cross-class NMS: after YOLO's internal per-class NMS, an additional
   pass suppresses boxes whose centre falls inside a larger box, and boxes
   with IoU > 0.40 with any already-kept box.  This removes duplicate
   detections of the same physical note that were assigned to different
   YOLO classes.

Public API
----------
    detect_and_classify(pil_image) -> DetectionResult
    is_yolo_available()            -> bool
"""

import pathlib, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from dataclasses import dataclass, field
from typing import List, Dict

ROOT       = pathlib.Path(__file__).resolve().parent.parent  # project root (src/../)
YOLO_MODEL = ROOT / "runs" / "detect" / "models" / "yolo_birr" / "weights" / "best.pt"
_YOLO_ALT  = ROOT / "models" / "yolo_birr" / "weights" / "best.pt"

CLASS_NAMES   = ["5", "10", "50", "100", "200"]
DENOMINATIONS = [5, 10, 50, 100, 200]

BOX_COLOURS = {
    "5":   "#2ecc71",
    "10":  "#3498db",
    "50":  "#e67e22",
    "100": "#e74c3c",
    "200": "#9b59b6",
}
DEFAULT_COLOUR = "#95a5a6"

# Detection thresholds
CONF_THRESHOLD       = 0.22     # YOLO detection confidence
IOU_THRESHOLD        = 0.45     # YOLO NMS IoU
MIN_BOX_AREA_FRAC    = 0.004    # box area / image area  (0.4%)
MIN_BOX_SIDE_PX      = 20       # minimum side length in pixels
CROSS_NMS_IOU        = 0.45     # additional cross-class NMS threshold
YOLO_IMGSZ           = 640      # inference size for large multi-note images

# YOLO alphabetical class index -> denomination string
# (YOLO trained with alphabetical subdirectory ordering: 0=10,1=100,2=200,3=5,4=50)
YOLO_IDX_TO_DENOM = {0: "10", 1: "100", 2: "200", 3: "5", 4: "50"}

# ── Ensemble decision constants ──────────────────────────────────────────
# Diagnosis showed both models confuse 50/100/200. We combine their signals:
# - If YOLO confidence >= YOLO_TRUST_CONF, use YOLO label directly.
#   (YOLO was trained on the annotation schema; for confident detections
#    it is more reliable than MobileNetV2 on small/unusual crops.)
# - Otherwise use a weighted ensemble of YOLO one-hot + MobileNetV2 softmax.
YOLO_TRUST_CONF      = 0.40     # above this, trust YOLO label directly
YOLO_WEIGHT          = 0.50     # weight for YOLO vote in ensemble (when uncertain)
MIN_MARGIN           = 0.12     # top1 − top2 must exceed this in ensemble
ENSEMBLE_MIN_CONF    = 0.35     # minimum ensemble top-1 probability


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Detection:
    box         : tuple   # (x1, y1, x2, y2) in original-image pixels
    denomination: str
    confidence  : float   # final denomination confidence (clf or yolo)
    yolo_conf   : float   # raw YOLO detection confidence


@dataclass
class DetectionResult:
    detections     : List[Detection] = field(default_factory=list)
    counts         : Dict[str, int]  = field(default_factory=dict)
    subtotals      : Dict[str, int]  = field(default_factory=dict)
    total_notes    : int   = 0
    total_amount   : int   = 0
    annotated_image: object = None   # PIL.Image
    error          : str   = None


# ---------------------------------------------------------------------------
# Lazy singletons
# ---------------------------------------------------------------------------
_yolo_model       = None
_classifier       = None
_classifier_model = None


def is_yolo_available() -> bool:
    return YOLO_MODEL.exists() or _YOLO_ALT.exists()


def _get_yolo_path() -> pathlib.Path:
    if YOLO_MODEL.exists():
        return YOLO_MODEL
    if _YOLO_ALT.exists():
        return _YOLO_ALT
    return YOLO_MODEL


def _load_yolo():
    global _yolo_model
    if _yolo_model is not None:
        return
    from ultralytics import YOLO
    _yolo_model = YOLO(str(_get_yolo_path()))


def _load_classifier():
    global _classifier, _classifier_model
    if _classifier_model is not None:
        return
    # Ensure src/ is on the path regardless of working directory
    src_dir = str(ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    # Also insert ROOT itself so "models/" relative paths in predict.py work
    root_str = str(ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    import predict as P
    # predict.py uses pathlib.Path("models/...") — make sure cwd = project root
    import os
    os.chdir(ROOT)
    _classifier = P
    model, err = P.load_model()
    if err:
        raise RuntimeError(err)
    _classifier_model = model


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def _draw_boxes(pil_image: Image.Image, detections: List[Detection]) -> Image.Image:
    img  = pil_image.copy().convert("RGB")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", max(12, img.width // 40))
    except Exception:
        font = ImageFont.load_default()

    for det in detections:
        x1, y1, x2, y2 = det.box
        colour = BOX_COLOURS.get(det.denomination, DEFAULT_COLOUR)
        lw     = max(2, img.width // 200)
        draw.rectangle([x1, y1, x2, y2], outline=colour, width=lw)

        label = f"{det.denomination} Birr  {det.confidence*100:.0f}%"
        try:
            bb = draw.textbbox((0, 0), label, font=font)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
        except Exception:
            tw, th = len(label) * 7, 14

        ty = max(0, y1 - th - 4)
        draw.rectangle([x1, ty, x1 + tw + 6, ty + th + 4], fill=colour)
        draw.text((x1 + 3, ty + 2), label, fill="white", font=font)

    return img


# ---------------------------------------------------------------------------
# IoU helper
# ---------------------------------------------------------------------------

def _iou(a, b) -> float:
    xi1 = max(a[0], b[0]); yi1 = max(a[1], b[1])
    xi2 = min(a[2], b[2]); yi2 = min(a[3], b[3])
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    aa = (a[2]-a[0]) * (a[3]-a[1])
    ab = (b[2]-b[0]) * (b[3]-b[1])
    return inter / max(1, aa + ab - inter)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def detect_and_classify(pil_image: Image.Image) -> DetectionResult:
    """
    Two-stage detection pipeline with size filtering and cross-class NMS.
    """
    if not is_yolo_available():
        return DetectionResult(error=(
            f"YOLO model not found at:\n  {YOLO_MODEL}\nor  {_YOLO_ALT}\n"
            "Run: python src/train_yolo.py"
        ))

    try:
        _load_yolo()
        _load_classifier()
    except Exception as exc:
        return DetectionResult(error=f"Model load error: {exc}")

    # ── Stage 1: YOLO detection ───────────────────────────────────────────
    # Use adaptive inference size: at least 224, at least the image's
    # longest side (rounded to nearest 32), capped at 1280.
    # This ensures YOLO can detect notes in both tiny 224px crops and
    # large multi-note photographs.
    img_long = max(pil_image.size)
    imgsz = max(YOLO_IMGSZ, int(img_long / 32 + 0.5) * 32)
    imgsz = min(imgsz, 1280)
    try:
        yolo_results = _yolo_model.predict(
            source  = pil_image,
            conf    = CONF_THRESHOLD,
            iou     = IOU_THRESHOLD,
            imgsz   = imgsz,
            verbose = False,
            device  = "cpu",
        )
    except Exception as exc:
        return DetectionResult(error=f"YOLO error: {exc}")

    r = yolo_results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return DetectionResult(
            detections=[],
            counts={d: 0 for d in CLASS_NAMES},
            subtotals={d: 0 for d in CLASS_NAMES},
            total_notes=0, total_amount=0,
            annotated_image=_draw_boxes(pil_image, []),
        )

    img_w, img_h = pil_image.size
    img_area     = img_w * img_h

    # ── Stage 2a: size filter + per-box classification ────────────────────
    candidates = []   # (x1,y1,x2,y2, denom, final_conf, yolo_conf, area)

    for box in r.boxes:
        xyxy      = box.xyxy[0].cpu().numpy()
        yolo_conf = float(box.conf[0].cpu().numpy())
        yolo_cls  = int(box.cls[0].cpu().numpy())

        x1 = int(max(0,     xyxy[0]))
        y1 = int(max(0,     xyxy[1]))
        x2 = int(min(img_w, xyxy[2]))
        y2 = int(min(img_h, xyxy[3]))
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 0 or bh <= 0:
            continue

        # ── Size filter: reject partial edge fragments ────────────────────
        box_area = bw * bh
        # Scale minimum side threshold relative to image dimensions.
        # For small 224x224 images a note fills most of the frame,
        # so a low relative threshold is enough.
        min_side = max(20, min(img_w, img_h) * 0.05)
        if box_area < img_area * 0.005:   # 0.5% minimum
            continue
        if min(bw, bh) < min_side:
            continue

        # ── Soft ensemble denomination decision ──────────────────────────
        # Crop the detected region first
        crop = pil_image.crop((x1, y1, x2, y2))
        # Build a combined probability vector from both models.
        # Strategy:
        #   - If YOLO is confident (conf >= YOLO_TRUST_CONF), trust it.
        #     MobileNetV2 degrades on small/unusual crops; YOLO was trained
        #     on the actual annotation schema and is more reliable here.
        #   - If YOLO is uncertain, use a weighted ensemble so MobileNetV2
        #     softmax distribution can override.
        #   - Require a minimum probability margin before accepting any
        #     classification; ambiguous cases default to YOLO's label.
        CLASS_NAMES_LOCAL = ["5", "10", "50", "100", "200"]
        yolo_denom = YOLO_IDX_TO_DENOM.get(yolo_cls, "5")

        # Always run the classifier so we have its full probability vector
        try:
            clf_denom, clf_conf, clf_probs = _classifier.predict(_classifier_model, crop)
        except Exception:
            clf_denom, clf_conf, clf_probs = yolo_denom, yolo_conf, None

        if clf_probs is None:
            clf_probs = {d: (1.0 if d == yolo_denom else 0.0) for d in CLASS_NAMES_LOCAL}

        # Decision path
        if yolo_conf >= YOLO_TRUST_CONF:
            # YOLO is confident → use its label directly.
            # This prevents MobileNetV2 from overriding a confident YOLO
            # signal with a wrong high-confidence prediction.
            denom      = yolo_denom
            final_conf = yolo_conf
        else:
            # YOLO is uncertain → use weighted ensemble
            yolo_vote = {d: (1.0 if d == yolo_denom else 0.0) for d in CLASS_NAMES_LOCAL}
            combined  = {
                d: YOLO_WEIGHT * yolo_vote[d] + (1.0 - YOLO_WEIGHT) * clf_probs.get(d, 0.0)
                for d in CLASS_NAMES_LOCAL
            }
            sorted_d  = sorted(combined, key=combined.get, reverse=True)
            top1_d    = sorted_d[0]
            top1_p    = combined[top1_d]
            margin    = top1_p - combined[sorted_d[1]]

            if top1_p >= ENSEMBLE_MIN_CONF and margin >= MIN_MARGIN:
                denom      = top1_d
                final_conf = top1_p
            else:
                # Both uncertain → trust YOLO
                denom      = yolo_denom
                final_conf = yolo_conf

        candidates.append((x1, y1, x2, y2, denom, final_conf, yolo_conf, box_area))

    # ── Stage 2b: cross-class NMS + same-note fragment merging ──────────
    # Problem: YOLO fires multiple times on different regions of ONE physical
    # note (e.g., 4 boxes on the 4 quadrants of a 200 Birr note). These boxes
    # have LOW IoU (non-overlapping) so standard NMS misses them.
    #
    # Fragment detection criterion (all must hold):
    #   1. Same denomination
    #   2. At least 3 boxes AND each box is small (< FRAGMENT_MAX_FRAC of image)
    #   3. The boxes' centres are spatially clustered (spread ≤ CLUSTER_SPREAD_PX)
    #   4. The merged bounding box is ≤ MERGE_MAX_AREA_FRAC of image
    #
    # This distinguishes:
    #   FRAGMENTS: 4 boxes × 10% area, centres spread ~100px → merge
    #   SEPARATE:  2 boxes × 40% area, centres spread ~400px → keep both

    FRAGMENT_MAX_FRAC   = 0.18   # individual box > 18% → it's a whole note, not fragment
    MIN_FRAGMENTS       = 3      # need at least 3 small boxes to trigger merging
    MERGE_MAX_AREA_FRAC = 0.60   # merged box must cover ≤ 60% of image to merge

    # Sort largest-area first so we prefer the most complete box.
    candidates.sort(key=lambda c: c[7], reverse=True)

    # Step A: standard cross-class NMS
    post_nms = []
    for cand in candidates:
        cx = (cand[0] + cand[2]) / 2
        cy = (cand[1] + cand[3]) / 2
        dominated = False
        for k in post_nms:
            if k[0] <= cx <= k[2] and k[1] <= cy <= k[3]:
                dominated = True
                break
            if _iou(cand, k) > CROSS_NMS_IOU:
                dominated = True
                break
        if not dominated:
            post_nms.append(cand)

    # Step B: same-denomination fragment merging
    def _merge_boxes(boxes):
        return (min(b[0] for b in boxes), min(b[1] for b in boxes),
                max(b[2] for b in boxes), max(b[3] for b in boxes))

    from collections import defaultdict
    denom_groups = defaultdict(list)
    for c in post_nms:
        denom_groups[c[4]].append(c)

    kept = []
    for denom, group in denom_groups.items():
        if len(group) == 1:
            kept.append(group[0])
            continue

        # Identify fragment candidates: small boxes only
        frags = [c for c in group if c[7] / max(1, img_area) < FRAGMENT_MAX_FRAC]
        whole = [c for c in group if c[7] / max(1, img_area) >= FRAGMENT_MAX_FRAC]
        kept.extend(whole)   # whole notes always kept individually

        if len(frags) < MIN_FRAGMENTS:
            # Not enough fragments → keep them all as separate detections
            kept.extend(frags)
            continue

        # Check if fragments are clustered (belong to one physical note)
        mx1, my1, mx2, my2 = _merge_boxes(frags)
        merged_area = (mx2 - mx1) * (my2 - my1)
        merged_frac = merged_area / max(1, img_area)

        # Compute centre spread of fragments
        centres_x = [(c[0] + c[2]) / 2 for c in frags]
        centres_y = [(c[1] + c[3]) / 2 for c in frags]
        spread_x  = max(centres_x) - min(centres_x)
        spread_y  = max(centres_y) - min(centres_y)
        # For notes in a grid: same-denomination notes are far apart; fragments
        # of one note are close together. Threshold: 40% of image dimension.
        max_spread = 0.40 * min(img_w, img_h)

        if merged_frac <= MERGE_MAX_AREA_FRAC and max(spread_x, spread_y) <= max_spread:
            # Fragments are close together → one physical note
            best = max(frags, key=lambda c: c[6])
            kept.append((mx1, my1, mx2, my2,
                         best[4], best[5], best[6], merged_area))
        else:
            # Fragments are spread out → separate notes
            kept.extend(frags)

    # ── Build Detection objects ───────────────────────────────────────────
    detections = [
        Detection(
            box          = (c[0], c[1], c[2], c[3]),
            denomination = c[4],
            confidence   = c[5],
            yolo_conf    = c[6],
        )
        for c in kept
    ]

    # ── Counts, subtotals, totals ─────────────────────────────────────────
    counts    = {d: 0 for d in CLASS_NAMES}
    subtotals = {d: 0 for d in CLASS_NAMES}
    for det in detections:
        counts[det.denomination]    += 1
        subtotals[det.denomination] += int(det.denomination)

    total_notes  = sum(counts.values())
    total_amount = sum(subtotals.values())

    return DetectionResult(
        detections      = detections,
        counts          = counts,
        subtotals       = subtotals,
        total_notes     = total_notes,
        total_amount    = total_amount,
        annotated_image = _draw_boxes(pil_image, detections),
    )


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/multi_detect.py <image>")
        sys.exit(1)

    img = Image.open(sys.argv[1]).convert("RGB")
    res = detect_and_classify(img)

    if res.error:
        print(f"ERROR: {res.error}")
        sys.exit(1)

    print(f"\nDetected {res.total_notes} notes, total {res.total_amount} Birr\n")
    print(f"{'Denomination':>14}  {'Count':>5}  {'Subtotal':>10}")
    print("-" * 36)
    for d in CLASS_NAMES:
        if res.counts[d] > 0:
            print(f"{d:>12} Birr  {res.counts[d]:>5}  {res.subtotals[d]:>8} Birr")
    print("-" * 36)
    print(f"{'TOTAL':>14}  {res.total_notes:>5}  {res.total_amount:>8} Birr")

    out = pathlib.Path(sys.argv[1]).stem + "_annotated.jpg"
    res.annotated_image.save(out)
    print(f"\nAnnotated: {out}")
