"""
presence.py  —  Fast two-stage pipeline for Ethiopian Birr Recognition.

Speed design
------------
A single combined Keras model outputs BOTH the 1280-d GAP features AND
the 5-class softmax probabilities in one forward pass, so the MobileNetV2
backbone runs exactly once per image (previously it ran twice).

After the first call the TF graph is JIT-compiled; each subsequent call
takes ~0.13 s on a modern CPU.

Stage 1 — EXPERIMENTAL Mahalanobis OOD check
  Flags images whose GAP features lie far outside the training distribution.
  Calibrated on note crops only — NOT on real-world "no-note" photos.
  Known blind spot: white/near-white backgrounds (training used white padding).

Stage 2 — Denomination classification
  Reads the softmax output from the same forward pass.
  Classes ["5","10","50","100","200"] — explicit training order.

Result labels
  "5"/"10"/"50"/"100"/"200"  → denomination detected
  RESULT_NO_BIRR             → OOD distance > threshold
  RESULT_UNCERTAIN           → borderline distance OR low softmax confidence
  RESULT_UNAVAILABLE         → presence_stats.npz missing (plain classify)
"""

import os
import pathlib
import numpy as np
from PIL import Image

_STATS_PATH = pathlib.Path("models/presence_stats.npz")

RESULT_NO_BIRR     = "No Ethiopian Birr detected."
RESULT_UNCERTAIN   = "Unable to determine. Please capture another image."
RESULT_UNAVAILABLE = "Presence check unavailable."

CLASS_NAMES      = ["5", "10", "50", "100", "200"]
MIN_SOFTMAX_CONF = 0.45
UNCERTAIN_FRAC   = 0.70   # (threshold * this) is the uncertain-zone lower bound

# --- module-level singletons (populated by _ensure_loaded) ----------------
_combined_model = None   # outputs [softmax_probs, gap_features] in one pass
_stats          = None   # dict: means, cov_inv, threshold
_warmup_done    = False


def is_presence_available() -> bool:
    return _STATS_PATH.exists()


# ---------------------------------------------------------------------------
# Loader  (called once; subsequent calls return immediately)
# ---------------------------------------------------------------------------

def _ensure_loaded():
    global _combined_model, _stats, _warmup_done

    if _combined_model is not None:
        return

    import tensorflow as tf
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    import predict as P

    # 1. Load the denomination model
    model, err = P.load_model()
    if err:
        raise RuntimeError(err)

    # 2. Find the GAP layer
    gap_layer = None
    for layer in reversed(model.layers):
        if "global_average_pooling" in layer.name:
            gap_layer = layer
            break
    if gap_layer is None:
        raise RuntimeError("GAP layer not found in denomination model.")

    # 3. Build ONE combined model: same input, two outputs
    #    output[0] = softmax probabilities  (5,)
    #    output[1] = GAP features           (1280,)
    _combined_model = tf.keras.Model(
        inputs  = model.input,
        outputs = [model.output, gap_layer.output],
        name    = "birr_combined"
    )

    # 4. Load OOD stats if available
    if _STATS_PATH.exists():
        data   = np.load(str(_STATS_PATH))
        _stats = {
            "means":     data["means"].astype(np.float64),
            "cov_inv":   data["cov_inv"].astype(np.float64),
            "threshold": float(data["threshold"]),
        }

    # 5. Compile prediction function using tf.function for minimal overhead,
    #    then warmup: run a dummy image so TF JIT-compiles the graph NOW.
    dummy = tf.constant(np.zeros((1, 224, 224, 3), dtype=np.float32))
    # Use model.__call__ (no overhead) wrapped in tf.function
    _combined_model._predict_fn = tf.function(
        lambda x: _combined_model(x, training=False),
        reduce_retracing=True
    )
    _combined_model._predict_fn(dummy)   # JIT compile
    _warmup_done = True


# ---------------------------------------------------------------------------
# Preprocessing  (identical to predict.py and training pipeline)
# ---------------------------------------------------------------------------

def _preprocess(pil_image: Image.Image) -> np.ndarray:
    """Identical to predict.py preprocessing pipeline."""
    import tensorflow as tf
    img = pil_image.convert("RGB").copy()
    img.thumbnail((224, 224), Image.LANCZOS)
    canvas = Image.new("RGB", (224, 224), (255, 255, 255))
    canvas.paste(img, ((224 - img.width) // 2, (224 - img.height) // 2))
    arr = np.array(canvas, dtype=np.float32)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return np.expand_dims(arr, 0)


# ---------------------------------------------------------------------------
# Mahalanobis distance  (vectorised, no Python loop over classes)
# ---------------------------------------------------------------------------

def _maha_min(features: np.ndarray) -> float:
    f     = features.astype(np.float64)
    diffs = _stats["means"] - f           # (5, 1280)
    tmp   = diffs @ _stats["cov_inv"]     # (5, 1280)
    sq    = (tmp * diffs).sum(axis=1)     # (5,)
    return float(sq.min())


# ---------------------------------------------------------------------------
# Result helper
# ---------------------------------------------------------------------------

def _result(stage, label, denom=None, confidence=0.0,
            all_probs=None, distance=None, threshold=None, warning=None):
    return {
        "stage":      stage,
        "label":      label,
        "denom":      denom,
        "confidence": confidence,
        "all_probs":  all_probs or {},
        "distance":   distance,
        "threshold":  threshold,
        "warning":    warning,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def screen(pil_image: Image.Image) -> dict:
    """
    Two-stage screen in a SINGLE backbone forward pass.

    Returns dict with keys:
        stage, label, denom, confidence, all_probs, distance, threshold, warning
    """
    # Load models + stats on first call (also runs JIT warmup)
    try:
        _ensure_loaded()
    except Exception as exc:
        return _result("error", RESULT_UNCERTAIN, warning=f"Load error: {exc}")

    # Preprocess
    try:
        arr = _preprocess(pil_image)
    except Exception as exc:
        return _result("error", RESULT_UNCERTAIN, warning=f"Preprocess error: {exc}")

    # Single forward pass using tf.function (no .predict() overhead)
    try:
        import tensorflow as tf
        inp = tf.constant(arr)
        outputs = _combined_model._predict_fn(inp)
        probs    = outputs[0].numpy()[0]   # shape (5,)
        features = outputs[1].numpy()[0]   # shape (1280,)
    except Exception as exc:
        return _result("error", RESULT_UNCERTAIN, warning=f"Inference error: {exc}")

    # Denomination result (always computed — needed for both paths)
    top_i     = int(np.argmax(probs))
    denom     = CLASS_NAMES[top_i]
    conf      = float(probs[top_i])
    all_probs = {CLASS_NAMES[i]: float(probs[i]) for i in range(5)}

    # ── Stage 1: OOD check (only if stats are loaded) ──────────────────────
    if _stats is not None:
        try:
            dist = _maha_min(features)
            thr  = _stats["threshold"]
        except Exception as exc:
            # OOD check failed — fall through to plain classification
            return _result("fallback",
                           f"{denom} Birr",
                           denom=denom, confidence=conf, all_probs=all_probs,
                           warning=f"OOD check failed: {exc}")

        uncertain_lo = thr * UNCERTAIN_FRAC

        if dist > thr:
            return _result("presence_rejected",
                           RESULT_NO_BIRR,
                           distance=dist, threshold=thr,
                           warning=(
                               "EXPERIMENTAL: based on feature-space distance only. "
                               "White/light backgrounds may not be reliably rejected."
                           ))

        if dist > uncertain_lo:
            return _result("uncertain",
                           RESULT_UNCERTAIN,
                           distance=dist, threshold=thr,
                           warning="Image features are near the distribution boundary.")
    else:
        dist, thr = None, None

    # ── Stage 2: low-confidence guard ──────────────────────────────────────
    if conf < MIN_SOFTMAX_CONF:
        return _result("uncertain",
                       RESULT_UNCERTAIN,
                       denom=denom, confidence=conf, all_probs=all_probs,
                       distance=dist, threshold=thr,
                       warning=f"Low confidence ({conf*100:.0f}%). Try a clearer photo.")

    return _result("classified",
                   f"{denom} Birr",
                   denom=denom, confidence=conf, all_probs=all_probs,
                   distance=dist, threshold=thr)
