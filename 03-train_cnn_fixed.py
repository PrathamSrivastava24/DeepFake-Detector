"""
Train the DeepFake CNN model for the Streamlit app.

Expected folders:
split_dataset/
    train/
        fake/
        real/
    val/
        fake/
        real/
    test/
        fake/
        real/

Model output:
tmp_checkpoint/best_model.keras

Class mapping:
fake = 0
real = 1

Therefore sigmoid output = P(REAL).
Input is RGB [0, 1] (matching webapp.py "divide by 255" preprocessing).
"""

from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

DATASET_PATH = Path("split_dataset")
CHECKPOINT_DIR = Path("tmp_checkpoint")
MODEL_PATH = CHECKPOINT_DIR / "best_model.keras"

IMAGE_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 12
LEARNING_RATE = 1e-4
SEED = 42

tf.keras.utils.set_random_seed(SEED)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

required_dirs = [
    DATASET_PATH / "train" / "real",
    DATASET_PATH / "train" / "fake",
    DATASET_PATH / "val" / "real",
    DATASET_PATH / "val" / "fake",
]

for folder in required_dirs:
    if not folder.is_dir():
        raise SystemExit(
            f"Dataset folder not found: {folder}\n"
            "Run 'python prepare_and_train.py' to download a dataset and train the model."
        )

image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def count_images(folder):
    return sum(
        1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in image_extensions
    )


print("\nDataset image counts:")
for split in ("train", "val", "test"):
    for label in ("real", "fake"):
        folder = DATASET_PATH / split / label
        if folder.is_dir():
            print(f"{split:5s} / {label:4s}: {count_images(folder)}")

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=10,
    width_shift_range=0.08,
    height_shift_range=0.08,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode="nearest",
)
valid_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

train_generator = train_datagen.flow_from_directory(
    str(DATASET_PATH / "train"),
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    color_mode="rgb",
    class_mode="binary",
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=SEED,
)

val_generator = valid_datagen.flow_from_directory(
    str(DATASET_PATH / "val"),
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    color_mode="rgb",
    class_mode="binary",
    batch_size=BATCH_SIZE,
    shuffle=False,
)

expected_mapping = {"fake": 0, "real": 1}
print("\nClass mapping:", train_generator.class_indices)
if (
    train_generator.class_indices != expected_mapping
    or val_generator.class_indices != expected_mapping
):
    raise SystemExit("Unexpected class mapping; expected {'fake': 0, 'real': 1}.")

if train_generator.samples < 4 or val_generator.samples < 2:
    raise SystemExit("Not enough training or validation images.")

print("\nBuilding ImageNet-pretrained EfficientNetB0 model...")
backbone = tf.keras.applications.EfficientNetB0(
    weights="imagenet",
    input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
    include_top=False,
    pooling="avg",
)
backbone.trainable = False

inputs = layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), name="normalized_rgb_image")
x = layers.Rescaling(255.0, name="restore_0_255")(inputs)
x = backbone(x, training=False)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.4)(x)
outputs = layers.Dense(1, activation="sigmoid", name="real_probability")(x)
model = models.Model(inputs, outputs)

model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
model.summary()

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=3,
        restore_best_weights=True,
        verbose=1,
    ),
    ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        verbose=1,
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=2,
        min_lr=1e-7,
        verbose=1,
    ),
]

print("\nTraining started...")
model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    callbacks=callbacks,
)

if not MODEL_PATH.exists():
    model.save(MODEL_PATH)

print("\n================================")
print("TRAINING COMPLETED")
print("================================")
print(f"Model saved at: {MODEL_PATH.resolve()}")
print("Output: sigmoid score = probability of REAL (fake=0, real=1).")
