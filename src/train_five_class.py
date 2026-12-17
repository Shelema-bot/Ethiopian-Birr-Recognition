"""
train_five_class.py
===================
Trains a MobileNetV2-based five-class Ethiopian Birr classifier.

Classes (fixed order): ["5", "10", "50", "100", "200"]

Saves:
  models/birr_five_class_best.keras   <- best val_accuracy checkpoint
  models/birr_five_class_final.keras  <- weights at end of training

Does NOT touch models/birr_best.keras (the original four-class model).

Run from the project root:
    python src/train_five_class.py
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
MODEL_DIR   = pathlib.Path("models")

# Class order is FIXED — must match app.py and src/predict.py
CLASS_NAMES = ["5", "10", "50", "100", "200"]
NUM_CLASSES = len(CLASS_NAMES)

IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32
EPOCHS      = 20          # more epochs than the 4-class model; early stopping handles it

BEST_MODEL  = MODEL_DIR / "birr_five_class_best.keras"
FINAL_MODEL = MODEL_DIR / "birr_five_class_final.keras"

# ---------------------------------------------------------------------------
# Verify dataset directories exist and are non-empty
# ---------------------------------------------------------------------------
def verify_dirs():
    for cls in CLASS_NAMES:
        for split, d in [("train", TRAIN_DIR), ("val", VAL_DIR)]:
            p = d / cls
            if not p.exists():
                raise FileNotFoundError(
                    "Missing: %s\n"
                    "Run src/add_five_birr.py first." % p
                )
            count = len(list(p.glob("*.jpg")))
            if count == 0:
                raise ValueError("Empty folder: %s" % p)
            print("  %s/%s : %d images" % (split, cls, count))

# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
def build_datasets():
    preprocess = tf.keras.applications.mobilenet_v2.preprocess_input

    def prepare(images, labels):
        return preprocess(images), labels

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

    print("\nDataset class order:", train_ds.class_names)
    print("Expected           :", CLASS_NAMES)
    assert train_ds.class_names == CLASS_NAMES, (
        "Class order mismatch! Got %s" % train_ds.class_names
    )

    train_ds = train_ds.map(prepare, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    val_ds   = val_ds.map(prepare,   num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

    return train_ds, val_ds

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_model():
    # Data augmentation (same as original train_model.py)
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomContrast(0.1),
    ], name="augmentation")

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False   # freeze pretrained layers for stage 1

    inputs  = tf.keras.Input(shape=(224, 224, 3))
    x       = augmentation(inputs)
    x       = base_model(x, training=False)
    x       = tf.keras.layers.GlobalAveragePooling2D()(x)
    x       = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("Five-Class Birr Model Training")
    print("Classes:", CLASS_NAMES)
    print("=" * 60)

    print("\nVerifying dataset folders...")
    verify_dirs()

    print("\nBuilding datasets...")
    train_ds, val_ds = build_datasets()

    print("\nBuilding model...")
    model = build_model()
    model.summary(print_fn=lambda x: print(" ", x))

    MODEL_DIR.mkdir(exist_ok=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(BEST_MODEL),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    print("\nTraining Stage 1 (frozen base)...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    # Save final weights
    model.save(str(FINAL_MODEL))

    best_epoch = int(tf.argmax(history.history["val_accuracy"]).numpy()) + 1
    best_val   = max(history.history["val_accuracy"])
    print("\n" + "=" * 60)
    print("Training complete.")
    print("  Best epoch      : %d" % best_epoch)
    print("  Best val acc    : %.4f (%.2f%%)" % (best_val, best_val * 100))
    print("  Best model      : %s" % BEST_MODEL)
    print("  Final model     : %s" % FINAL_MODEL)
    print("=" * 60)
    print("\nNext step: run src/evaluate_five_class.py")


if __name__ == "__main__":
    main()
