"""
train_five_class_v2.py
======================
Clean two-stage training + fine-tuning for the five-class Ethiopian Birr
classifier (["5", "10", "50", "100", "200"]).

Fixes the critical bugs in train_five_class.py / fine_tune_five_class.py:
  1. Applies all data augmentation in [0, 255] pixel space BEFORE
     mobilenet_v2.preprocess_input, eliminating the Keras RandomContrast
     value_range=[0, 255] bug that clipped [-1, 0) pixels to 0 during training.
  2. Uses constant white padding (fill_value=255.0) for rotation/zoom/shift
     to match the white-canvas preprocessing pipeline.
  3. Trains Stage 1 (frozen backbone) then Stage 2 (top 50 MobileNetV2 layers
     unfrozen, BatchNorm layers kept frozen) with label smoothing and
     validation-monitored checkpointing.
  4. Saves to a NEW model path (models/birr_five_class_v2_best.keras) so all
     original models remain untouched.

Run from project root:
    python src/train_five_class_v2.py
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import pathlib
import numpy as np
import tensorflow as tf

TRAIN_DIR   = pathlib.Path("dataset/ready/train")
VAL_DIR     = pathlib.Path("dataset/ready/validation")
TEST_DIR    = pathlib.Path("dataset/ready/test")
MODEL_DIR   = pathlib.Path("models")

CLASS_NAMES = ["5", "10", "50", "100", "200"]
NUM_CLASSES = len(CLASS_NAMES)
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32

STAGE1_EPOCHS   = 10
STAGE2_EPOCHS   = 15
UNFREEZE_LAST_N = 50

BEST_OUT  = MODEL_DIR / "birr_five_class_v2_best.keras"
FINAL_OUT = MODEL_DIR / "birr_five_class_v2_final.keras"


def compute_class_weights():
    counts = []
    for cls in CLASS_NAMES:
        n = len(list((TRAIN_DIR / cls).glob("*.jpg")))
        if n == 0:
            raise ValueError(f"Empty training folder: {TRAIN_DIR / cls}")
        counts.append(n)
    total = sum(counts)
    weights = {i: total / (NUM_CLASSES * c) for i, c in enumerate(counts)}
    print("Train counts:", dict(zip(CLASS_NAMES, counts)))
    print("Class weights:", {CLASS_NAMES[i]: round(w, 4) for i, w in weights.items()})
    return weights


def build_datasets():
    AUTOTUNE = tf.data.AUTOTUNE
    preprocess = tf.keras.applications.mobilenet_v2.preprocess_input

    train_raw = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_names=CLASS_NAMES,
        label_mode="categorical",
        shuffle=True,
        seed=42,
    )
    val_raw = tf.keras.utils.image_dataset_from_directory(
        VAL_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_names=CLASS_NAMES,
        label_mode="categorical",
        shuffle=False,
    )

    assert train_raw.class_names == CLASS_NAMES
    assert val_raw.class_names == CLASS_NAMES

    # Augmentation strictly in [0, 255] BEFORE preprocess_input([-1, 1])
    augment = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.08, fill_mode="constant", fill_value=255.0),
        tf.keras.layers.RandomZoom((-0.10, 0.25), fill_mode="constant", fill_value=255.0),
        tf.keras.layers.RandomTranslation(0.06, 0.06, fill_mode="constant", fill_value=255.0),
        tf.keras.layers.RandomContrast(0.15, value_range=(0, 255)),
        tf.keras.layers.RandomBrightness(0.10, value_range=(0, 255)),
    ], name="train_augmentation")

    def prep_train(images, labels):
        images = tf.cast(images, tf.float32)
        images = augment(images, training=True)
        images = tf.clip_by_value(images, 0.0, 255.0)
        images = preprocess(images)
        return images, labels

    def prep_val(images, labels):
        images = tf.cast(images, tf.float32)
        images = preprocess(images)
        return images, labels

    train_ds = train_raw.map(prep_train, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    val_ds   = val_raw.map(prep_val, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    return train_ds, val_ds


def build_model():
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs  = tf.keras.Input(shape=(224, 224, 3), name="input_image")
    x       = base_model(inputs, training=False)
    x       = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling2d")(x)
    x       = tf.keras.layers.Dropout(0.35, name="head_dropout")(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", name="predictions")(x)

    return tf.keras.Model(inputs, outputs, name="birr_mobilenetv2_v2"), base_model


def main():
    tf.keras.utils.set_random_seed(42)
    MODEL_DIR.mkdir(exist_ok=True)

    print("=" * 64)
    print("Five-Class Ethiopian Birr v2 Training (Clean [0,255] Augmentation)")
    print("=" * 64)

    class_weights = compute_class_weights()
    train_ds, val_ds = build_datasets()
    model, base_model = build_model()

    # Stage 1: train classification head
    print("\n--- Stage 1: Frozen MobileNetV2 Head Training ---")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    s1_callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1
        ),
    ]
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=STAGE1_EPOCHS,
        callbacks=s1_callbacks,
        class_weight=class_weights,
    )

    # Stage 2: unfreeze top layers (BatchNorm frozen)
    print(f"\n--- Stage 2: Fine-Tuning Top {UNFREEZE_LAST_N} MobileNetV2 Layers ---")
    base_model.trainable = True
    for layer in base_model.layers[:-UNFREEZE_LAST_N]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    trainable_cnt = sum(1 for l in base_model.layers if l.trainable)
    print(f"Trainable base layers: {trainable_cnt}/{len(base_model.layers)}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    s2_callbacks = [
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
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=STAGE2_EPOCHS,
        callbacks=s2_callbacks,
        class_weight=class_weights,
    )
    model.save(str(FINAL_OUT))

    best_val = max(history.history["val_accuracy"])
    best_ep = history.history["val_accuracy"].index(best_val) + 1
    print("\n" + "=" * 64)
    print(f"Training complete. Best val_accuracy: {best_val*100:.2f}% at epoch {best_ep}")
    print(f"Best model saved to: {BEST_OUT}")
    print("=" * 64)


if __name__ == "__main__":
    main()
