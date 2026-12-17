"""
fine_tune_five_class.py
=======================
Stage 2 fine-tuning of the five-class Ethiopian Birr model.

Problem being addressed
-----------------------
The Stage 1 model (birr_five_class_best.keras) achieves 77.66% test accuracy
but misclassifies 93/173 (53.8%) 100 Birr images as 5 Birr. Visual inspection
shows no difference in brightness, contrast, or aspect ratio between correctly
and incorrectly classified 100 Birr images — the confusion is caused by the
frozen backbone mapping 100 Birr and 5 Birr crops to overlapping feature
vectors (they share similar warm/orange tones on Ethiopian notes).

Strategy
--------
1. Load birr_five_class_best.keras (Stage 1 best, val_acc 82.42%).
2. Unfreeze the last 30 layers of MobileNetV2; keep BatchNorm layers frozen
   (same approach validated by existing fine_tune.py on the 4-class model).
3. Recompile with Adam lr=1e-5 (100x lower than Stage 1 lr=1e-3).
4. Apply class weights to up-weight 100 Birr errors during training.
   Class weight for 100 is set to 2.5 — justified because 100 Birr is the
   single failing class and the confusion is severe (F1=0.52).
5. Use early stopping (patience=4) monitoring val_accuracy; save best
   checkpoint to birr_five_class_ft_best.keras.

What is NOT changed
-------------------
- Dataset (train/val/test splits are identical to Stage 1)
- Test set (never used during training or model selection)
- Original models (birr_best.keras, birr_five_class_best.keras)
- Class order: ["5", "10", "50", "100", "200"]

Outputs
-------
- models/birr_five_class_ft_best.keras  — best val_accuracy checkpoint
- models/birr_five_class_ft_final.keras — weights at the end of training

Run from project root:
    python src/fine_tune_five_class.py > ft5_out.txt 2> ft5_err.txt
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import pathlib
import tensorflow as tf

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TRAIN_DIR   = pathlib.Path("dataset/ready/train")
VAL_DIR     = pathlib.Path("dataset/ready/validation")
MODEL_IN    = pathlib.Path("models/birr_five_class_best.keras")
BEST_OUT    = pathlib.Path("models/birr_five_class_ft_best.keras")
FINAL_OUT   = pathlib.Path("models/birr_five_class_ft_final.keras")

CLASS_NAMES = ["5", "10", "50", "100", "200"]
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32
MAX_EPOCHS  = 20
LR          = 1e-5

# Class weights: 100 Birr is severely under-performing (F1=0.52, recall=35%).
# Weighting it higher forces the model to penalise 100 Birr misclassifications
# more during gradient updates. Other classes remain at 1.0.
# Index order matches CLASS_NAMES: 0=5, 1=10, 2=50, 3=100, 4=200
CLASS_WEIGHTS = {0: 1.0, 1: 1.0, 2: 1.0, 3: 2.5, 4: 1.0}

UNFREEZE_LAST_N = 30   # number of base-model layers to unfreeze from the top

# ---------------------------------------------------------------------------
# Verify prerequisites
# ---------------------------------------------------------------------------
print("=" * 60)
print("Five-Class Birr — Stage 2 Fine-Tuning")
print(f"Classes : {CLASS_NAMES}")
print(f"LR      : {LR}")
print(f"Weights : {CLASS_WEIGHTS}")
print(f"Unfreeze: last {UNFREEZE_LAST_N} base layers (BatchNorm always frozen)")
print("=" * 60)

for path, label in [(MODEL_IN, "Input model"),
                    (TRAIN_DIR, "Train dir"),
                    (VAL_DIR,   "Val dir")]:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path.resolve()}")

pathlib.Path("models").mkdir(exist_ok=True)

# Safety check: original models must remain untouched
for protected in ["models/birr_best.keras",
                  "models/birr_five_class_best.keras"]:
    p = pathlib.Path(protected)
    if not p.exists():
        raise RuntimeError(f"Protected model missing — aborting: {p}")

# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
print("\nBuilding datasets...")

AUTOTUNE = tf.data.AUTOTUNE

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="categorical",
    shuffle=True,
    seed=42,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="categorical",
    shuffle=False,
)

# Confirm class order matches our expectation
assert train_ds.class_names == CLASS_NAMES, (
    f"Class order mismatch: got {train_ds.class_names}, expected {CLASS_NAMES}"
)

def preprocess(images, labels):
    return tf.keras.applications.mobilenet_v2.preprocess_input(images), labels

train_ds = train_ds.map(preprocess, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
val_ds   = val_ds.map(preprocess,   num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

print(f"  Train class order : {CLASS_NAMES}")
print(f"  Val   class order : {CLASS_NAMES}")

# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------
print(f"\nLoading model from {MODEL_IN}...")
model = tf.keras.models.load_model(str(MODEL_IN))
print(f"  Input shape : {model.input_shape}")
print(f"  Output shape: {model.output_shape}")

# ---------------------------------------------------------------------------
# Find MobileNetV2 sub-model
# ---------------------------------------------------------------------------
# Search specifically for the MobileNetV2 layer by name prefix, not just the
# first tf.keras.Model found — the augmentation Sequential is also a sub-model
# and is encountered first in model.layers, which would be wrong to unfreeze.
base_model = None
for layer in model.layers:
    if isinstance(layer, tf.keras.Model) and "mobilenet" in layer.name.lower():
        base_model = layer
        break

if base_model is None:
    # Fallback: pick the largest sub-model by layer count
    sub_models = [l for l in model.layers if isinstance(l, tf.keras.Model)]
    if sub_models:
        base_model = max(sub_models, key=lambda m: len(m.layers))
        print(f"  Warning: MobileNetV2 not found by name; "
              f"using largest sub-model: {base_model.name}")
    else:
        raise RuntimeError(
            "Could not find MobileNetV2 sub-model inside the loaded model. "
            "Layer names: " + str([l.name for l in model.layers])
        )

print(f"  Base model  : {base_model.name}  ({len(base_model.layers)} layers)")

# ---------------------------------------------------------------------------
# Surgical unfreezing — last N layers, BatchNorm always frozen
# ---------------------------------------------------------------------------
base_model.trainable = True

# Re-freeze everything below the top N
for layer in base_model.layers[:-UNFREEZE_LAST_N]:
    layer.trainable = False

# Keep ALL BatchNormalization layers frozen regardless of position.
# Unfreezing BN with a small batch size destabilises the running statistics
# accumulated during ImageNet pretraining.
bn_frozen = 0
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False
        bn_frozen += 1

trainable_base = sum(1 for l in base_model.layers if l.trainable)
total_base     = len(base_model.layers)
trainable_all  = sum(1 for l in model.layers if l.trainable)

print(f"\nAfter unfreezing:")
print(f"  Base model trainable layers : {trainable_base} / {total_base}")
print(f"  BatchNorm layers frozen     : {bn_frozen}")
print(f"  Total model trainable layers: {trainable_all}")

# ---------------------------------------------------------------------------
# Recompile at fine-tuning LR
# ---------------------------------------------------------------------------
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary(line_length=90, show_trainable=True)

# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        str(BEST_OUT),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1,
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=4,
        restore_best_weights=True,
        verbose=1,
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_accuracy",
        factor=0.5,
        patience=2,
        min_lr=1e-7,
        verbose=1,
    ),
]

# ---------------------------------------------------------------------------
# Fine-tune
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("Starting fine-tuning...")
print("=" * 60)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=MAX_EPOCHS,
    callbacks=callbacks,
    class_weight=CLASS_WEIGHTS,
)

# ---------------------------------------------------------------------------
# Save final weights
# ---------------------------------------------------------------------------
model.save(str(FINAL_OUT))

best_val_acc  = max(history.history["val_accuracy"])
best_epoch    = history.history["val_accuracy"].index(best_val_acc) + 1

print("\n" + "=" * 60)
print("Fine-tuning complete.")
print(f"  Best epoch    : {best_epoch}")
print(f"  Best val acc  : {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
print(f"  Best model    : {BEST_OUT}")
print(f"  Final model   : {FINAL_OUT}")
print("=" * 60)
print("Next step: run src/evaluate_five_class_ft.py")
