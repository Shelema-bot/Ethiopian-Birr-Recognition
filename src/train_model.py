
import tensorflow as tf
from pathlib import Path

# Dataset folders
TRAIN_DIR = Path("dataset/ready/train")
VAL_DIR = Path("dataset/ready/validation")

# Model settings
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15

CLASS_NAMES = ["10", "50", "100", "200"]

# Load training images
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="categorical",
    shuffle=True,
    seed=42
)

# Load validation images
val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="categorical",
    shuffle=False
)

print("Class order:", train_ds.class_names)

# MobileNetV2 image preprocessing
preprocess = tf.keras.applications.mobilenet_v2.preprocess_input

def prepare_dataset(images, labels):
    images = preprocess(images)
    return images, labels

AUTOTUNE = tf.data.AUTOTUNE

train_ds = (
    train_ds
    .map(prepare_dataset, num_parallel_calls=AUTOTUNE)
    .prefetch(AUTOTUNE)
)

val_ds = (
    val_ds
    .map(prepare_dataset, num_parallel_calls=AUTOTUNE)
    .prefetch(AUTOTUNE)
)

# Data augmentation
augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomContrast(0.1)
])

# Load MobileNetV2 without its original classification layer
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers initially
base_model.trainable = False

# Build our classification model
inputs = tf.keras.Input(shape=(224, 224, 3))

x = augmentation(inputs)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)

outputs = tf.keras.layers.Dense(
    4,
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Save the best model during training
Path("models").mkdir(exist_ok=True)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "models/birr_best.keras",
        monitor="val_accuracy",
        save_best_only=True,
        mode="max"
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    )
]

# Display model architecture
model.summary()

# Train
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# Save final model
model.save("models/birr_final.keras")

print("\nTraining completed!")
print("Best model: models/birr_best.keras")
print("Final model: models/birr_final.keras")
