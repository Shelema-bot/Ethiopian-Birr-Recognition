"""
predict.py — Reusable prediction module for the Ethiopian Birr Recognition System.

Usage from app.py:
    from src.predict import load_model, preprocess_image, predict

This module is intentionally standalone: it imports TensorFlow lazily so that
other src/ scripts that don't need TF can still import from this file without
the overhead of loading the full TF runtime.
"""

import pathlib
import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Configuration — must match the training setup exactly
# ---------------------------------------------------------------------------
# Five-class model (5, 10, 50, 100, 200 Birr)
MODEL_PATH  = pathlib.Path("models/birr_five_class_ft_best.keras")
IMG_SIZE    = 224
# Class order matches the explicit class_names parameter passed during training.
# train_five_class.py and fine_tune_five_class.py both called
# image_dataset_from_directory with class_names=["5","10","50","100","200"],
# so neuron 0="5", 1="10", 2="50", 3="100", 4="200".
CLASS_NAMES = ["5", "10", "50", "100", "200"]

# Previous 5-class model (Stage 1) kept as backup — do NOT overwrite
LEGACY_MODEL_PATH = pathlib.Path("models/birr_five_class_best.keras")


# ---------------------------------------------------------------------------
# Model loader
# ---------------------------------------------------------------------------
def load_model():
    """
    Load the Keras model from disk.

    Returns
    -------
    model : tf.keras.Model or None
    error : str or None — error message if loading failed, otherwise None
    """
    try:
        import tensorflow as tf  # lazy import

        if not MODEL_PATH.exists():
            return None, f"Model file not found: {MODEL_PATH.resolve()}"

        model = tf.keras.models.load_model(str(MODEL_PATH))
        return model, None

    except Exception as exc:
        return None, f"Could not load model: {exc}"


# ---------------------------------------------------------------------------
# Preprocessing — mirrors src/prepare_images.py + MobileNetV2 preprocessing
# ---------------------------------------------------------------------------
def preprocess_image(pil_image: Image.Image) -> "np.ndarray":
    """
    Prepare a PIL image for inference.

    Steps (must match the training pipeline exactly):
      1. Convert to RGB.
      2. Resize to fit within 224×224 while preserving aspect ratio
         (same behaviour as PIL.Image.thumbnail).
      3. Paste centred on a plain white 224×224 canvas.
      4. Apply tf.keras.applications.mobilenet_v2.preprocess_input,
         which rescales pixel values from [0, 255] to [-1, 1].
      5. Add a batch dimension → shape (1, 224, 224, 3).

    Parameters
    ----------
    pil_image : PIL.Image.Image

    Returns
    -------
    np.ndarray of shape (1, 224, 224, 3), dtype float32
    """
    import tensorflow as tf  # lazy import

    # Step 1 — ensure RGB (handles RGBA, grayscale, etc.)
    image = pil_image.convert("RGB")

    # Step 2 — aspect-ratio-preserving resize
    image = image.copy()
    image.thumbnail((IMG_SIZE, IMG_SIZE), Image.LANCZOS)

    # Step 3 — white canvas, banknote centred
    canvas = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (255, 255, 255))
    x_off  = (IMG_SIZE - image.width)  // 2
    y_off  = (IMG_SIZE - image.height) // 2
    canvas.paste(image, (x_off, y_off))

    # Step 4 — MobileNetV2 normalisation to [-1, 1]
    img_array = np.array(canvas, dtype=np.float32)
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)

    # Step 5 — batch dimension
    return np.expand_dims(img_array, axis=0)


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def predict(model, pil_image: Image.Image) -> tuple:
    """
    Run inference on a single PIL image.

    Parameters
    ----------
    model      : loaded tf.keras.Model
    pil_image  : PIL.Image.Image

    Returns
    -------
    denomination : str   — predicted class, e.g. "50"
    confidence   : float — probability of the top class, e.g. 0.798
    all_probs    : dict  — {class_name: probability} for all five classes

    Raises
    ------
    Exception on preprocessing or inference failure.
    """
    input_array   = preprocess_image(pil_image)
    probabilities = model.predict(input_array, verbose=0)[0]   # shape (5,)

    top_index    = int(np.argmax(probabilities))
    denomination = CLASS_NAMES[top_index]
    confidence   = float(probabilities[top_index])
    all_probs    = {
        CLASS_NAMES[i]: float(probabilities[i])
        for i in range(len(CLASS_NAMES))
    }

    return denomination, confidence, all_probs
