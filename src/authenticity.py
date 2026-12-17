"""
authenticity.py
===============
Authenticity-screening module for the Ethiopian Birr Recognition System.

STATUS: NOT YET OPERATIONAL — no trained screening model exists because no
reliably-labeled, legally-usable counterfeit-note dataset is available.
This module defines the full screening contract so that when suitable data
is obtained and a model is trained (see DATA_REQUIREMENTS in this file and
IMPROVEMENT/COUNTERFEIT reports), it can be dropped in at:

    models/authenticity_model.keras

Model contract
--------------
  Input : (None, 224, 224, 3), MobileNetV2 preprocessing (pixels in [-1, 1])
  Output: (None, 2) softmax over ["genuine", "counterfeit"]

Result contract (three states)
------------------------------
  "Likely genuine"          genuine_prob >= HIGH_THRESHOLD
  "Potentially counterfeit" counterfeit_prob >= HIGH_THRESHOLD
  "Unable to determine"     neither class confident enough

The "Unable to determine" state is the default and is returned whenever
the screening model is absent, fails to load, or produces low-confidence
output. The app must NEVER present an unofficial authenticity guess as
authoritative.

Safety rules enforced by this module
-------------------------------------
  - No prediction is described as official authentication.
  - Unavailable model => explicit unavailable result, never a fallback guess.
  - Errors are swallowed and converted to "Unable to determine" so the UI
    can render a safe message instead of crashing or guessing.
"""

import os
import pathlib
import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_PATH   = pathlib.Path("models/authenticity_model.keras")
IMG_SIZE     = 224

# Class order of the screening model's output (index 0 = genuine)
CLASS_NAMES  = ["genuine", "counterfeit"]

# Confidence threshold: below this, the result is "Unable to determine".
HIGH_THRESHOLD = 0.60

# Valid result labels (returned by screen())
RESULT_LIKELY_GENUINE  = "Likely genuine"
RESULT_POTENTIALLY_FAKE = "Potentially counterfeit"
RESULT_UNABLE = "Unable to determine"

# ---------------------------------------------------------------------------
# Data requirements — what must exist BEFORE a screening model can be trained
# ---------------------------------------------------------------------------
DATA_REQUIREMENTS = [
    "1. A dataset of images of Ethiopian Birr notes reliably labeled as "
    "COUNTERFEIT, with a documented, lawful source and permission to use "
    "for research (e.g. released by a central bank or academic institution).",
    "2. A matching set of GENUINE notes of the same denominations, captured "
    "with comparable cameras, lighting, and resolution.",
    "3. At least several hundred images per class per denomination "
    "(counterfeits are rare; even a few hundred per denomination allows "
    "a meaningful screening baseline).",
    "4. Per-note grouping metadata (same physical note must not appear in "
    "both train and test splits).",
    "5. Coverage of all five denominations (5, 10, 50, 100, 200 Birr), "
    "with separate evaluation per denomination.",
    "6. Ideally, images of varying quality so the model can learn to say "
    "'Unable to determine' for unclear photos rather than guessing.",
]


def is_available() -> bool:
    """True if a screening model file exists on disk."""
    return MODEL_PATH.exists()


def _preprocess(pil_image: Image.Image) -> np.ndarray:
    """Same preprocessing as the denomination model (thumbnail + white canvas
    + MobileNetV2 normalisation). Kept identical so both models see the
    same input distribution."""
    import tensorflow as tf

    img = pil_image.convert("RGB")
    img = img.copy()
    img.thumbnail((IMG_SIZE, IMG_SIZE), Image.LANCZOS)

    canvas = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (255, 255, 255))
    canvas.paste(img, ((IMG_SIZE - img.width) // 2,
                       (IMG_SIZE - img.height) // 2))

    arr = np.array(canvas, dtype=np.float32)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


def screen(pil_image: Image.Image) -> dict:
    """
    Screen a note image for authenticity.

    Returns a dict with:
      available : bool   — False when no screening model exists
      label     : str    — one of the three result labels
      confidence: float  — confidence of the reported label (0 when unavailable)
      probs     : dict   — {class: probability} (empty when unavailable)
      note      : str    — human-readable explanation / limitation

    This function NEVER claims official authentication and NEVER guesses when
    evidence is insufficient.
    """
    unavailable = {
        "available": False,
        "label": RESULT_UNABLE,
        "confidence": 0.0,
        "probs": {},
        "note": (
            "Authenticity screening is not yet available: no trained "
            "screening model exists, because no reliably-labeled "
            "counterfeit-note dataset was found. No authenticity "
            "assessment is being made for this image."
        ),
    }

    if not is_available():
        return unavailable

    try:
        import tensorflow as tf

        model = tf.keras.models.load_model(str(MODEL_PATH))

        if model.output_shape[-1] != 2:
            return {
                **unavailable,
                "note": "Screening model has an invalid output shape.",
            }

        arr = _preprocess(pil_image)
        probs = model.predict(arr, verbose=0)[0]

        genuine_prob      = float(probs[0])
        counterfeit_prob  = float(probs[1])

        if genuine_prob >= HIGH_THRESHOLD:
            label, confidence = RESULT_LIKELY_GENUINE, genuine_prob
        elif counterfeit_prob >= HIGH_THRESHOLD:
            label, confidence = RESULT_POTENTIALLY_FAKE, counterfeit_prob
        else:
            label, confidence = RESULT_UNABLE, max(genuine_prob, counterfeit_prob)

        return {
            "available": True,
            "label": label,
            "confidence": confidence,
            "probs": {
                "genuine": genuine_prob,
                "counterfeit": counterfeit_prob,
            },
            "note": (
                "Experimental AI-based screening only. This is NOT official "
                "authentication. If a note is suspected to be counterfeit, "
                "seek verification from an authorized financial institution."
            ),
        }

    except Exception:
        # Any failure degrades safely to "Unable to determine" — never a guess.
        return {
            "available": True,
            "label": RESULT_UNABLE,
            "confidence": 0.0,
            "probs": {},
            "note": (
                "Screening could not be completed due to a technical error. "
                "No authenticity assessment is being made."
            ),
        }
