
import tensorflow as tf
from pathlib import Path

TRAIN_DIR = Path("dataset/ready/train")
VAL_DIR = Path("dataset/ready/validation")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10

CLASS_NAMES = ["10", "50", "100", "200"]

print("Loading datasets...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="categorical",
    shuffle=True,
    seed=42
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="categorical",
    shuffle=False
)

def prepare_dataset(images, labels):
    images = tf.keras.applications.mobilenet_v2.preprocess_input(images)
    return images, labels

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.map(
    prepare_dataset,
    num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)

val_ds = val_ds.map(
    prepare_dataset,
    num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)

print("Loading Stage 1 model...")

model = tf.keras.models.load_model(
    "models/birr_stage1_backup.keras"
)

# Find the MobileNetV2 base model
base_model = None

for layer in model.layers:
    if isinstance(layer, tf.keras.Model):
        base_model = layer
        break

if base_model is None:
    raise RuntimeError("MobileNetV2 base model not found!")

# Unfreeze only the later layers
base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep Batch Normalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

print("Trainable layers:", sum(
    layer.trainable for layer in base_model.layers
))

# Compile with a very small learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "models/birr_finetuned_best.keras",
        monitor="val_accuracy",
        save_best_only=True,
        mode="max"
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )
]

print("Starting fine-tuning...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

model.save("models/birr_finetuned_final.keras")

print("\nFine-tuning completed!")
print("Best model: models/birr_finetuned_best.keras")
