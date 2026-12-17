"""
DeepFake detector training with ImageNet-pretrained EfficientNetB0.

Uses C:\\DeepFakeDataset if available, otherwise falls back to split_dataset/.
Input is RGB float [0,1], matching the existing webapp preprocessing.
The model rescales to [0,255] before EfficientNetB0.
"""

import os
from pathlib import Path
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

DEFAULT_ROOT = Path(os.environ.get("DEEPFAKE_DATASET_DIR", r"C:\DeepFakeDataset"))
DATA_ROOT = DEFAULT_ROOT if DEFAULT_ROOT.is_dir() else Path("split_dataset")
OUTPUT_DIR = Path("tmp_checkpoint")
MODEL_PATH = OUTPUT_DIR / "best_model.keras"

IMAGE_SIZE = 128
BATCH_SIZE = 8
MAX_PER_CLASS = 5000
EPOCHS = 8
LEARNING_RATE = 1e-4
SEED = 42
AUTOTUNE = tf.data.AUTOTUNE
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

tf.keras.utils.set_random_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def find_class_folder(parent: Path, name: str) -> Path:
    for candidate in (name.upper(), name.lower(), name.capitalize()):
        p = parent / candidate
        if p.is_dir():
            return p
    return parent / name


def list_images(folder: Path):
    if not folder.is_dir():
        raise SystemExit(
            f"Folder not found: {folder}\n"
            "Provide C:\\DeepFakeDataset or run 'python prepare_and_train.py' first."
        )
    return [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS]


train_fake = list_images(find_class_folder(DATA_ROOT / "train", "fake"))
train_real = list_images(find_class_folder(DATA_ROOT / "train", "real"))
test_fake = list_images(find_class_folder(DATA_ROOT / "test", "fake"))
test_real = list_images(find_class_folder(DATA_ROOT / "test", "real"))

print(f"Using dataset root: {DATA_ROOT.resolve()}")
print("Found image counts:")
print(f"Train FAKE: {len(train_fake):,}")
print(f"Train REAL: {len(train_real):,}")
print(f"Test  FAKE: {len(test_fake):,}")
print(f"Test  REAL: {len(test_real):,}")

if min(len(train_fake), len(train_real), len(test_fake), len(test_real)) == 0:
    raise SystemExit("One or more class folders are empty.")

rng = random.Random(SEED)
rng.shuffle(train_fake)
rng.shuffle(train_real)
train_fake = train_fake[: min(MAX_PER_CLASS, len(train_fake))]
train_real = train_real[: min(MAX_PER_CLASS, len(train_real))]

paths = [str(p) for p in train_fake] + [str(p) for p in train_real]
labels = [0] * len(train_fake) + [1] * len(train_real)

train_paths, val_paths, train_labels, val_labels = train_test_split(
    paths, labels, test_size=0.20, random_state=SEED, stratify=labels
)

print(f"\nSelected: {len(paths):,} balanced images")
print(f"Training: {len(train_paths):,} | Validation: {len(val_paths):,}")
print("Class mapping: FAKE=0, REAL=1")


def decode_image(path, label):
    raw = tf.io.read_file(path)
    image = tf.io.decode_image(raw, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, [IMAGE_SIZE, IMAGE_SIZE])
    image = tf.cast(image, tf.float32) / 255.0
    return image, tf.cast(label, tf.float32)


def augment_image(image, label):
    image = tf.image.random_flip_left_right(image)
    return image, label


def make_dataset(file_paths, file_labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((file_paths, file_labels))
    if training:
        ds = ds.shuffle(min(len(file_paths), 10000), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(decode_image, num_parallel_calls=AUTOTUNE)
    if training:
        ds = ds.map(augment_image, num_parallel_calls=AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)


train_ds = make_dataset(train_paths, train_labels, training=True)
val_ds = make_dataset(val_paths, val_labels)

test_paths = [str(p) for p in test_fake] + [str(p) for p in test_real]
test_labels = [0] * len(test_fake) + [1] * len(test_real)
test_ds = make_dataset(test_paths, test_labels)

print("\nLoading ImageNet-pretrained EfficientNetB0...")
backbone = tf.keras.applications.EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
    pooling="avg",
)
backbone.trainable = False

inputs = layers.Input((IMAGE_SIZE, IMAGE_SIZE, 3), name="normalized_rgb_image")
x = layers.Rescaling(255.0, name="restore_0_255")(inputs)
x = backbone(x, training=False)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.4)(x)
outputs = layers.Dense(1, activation="sigmoid", name="real_probability")(x)
model = Model(inputs, outputs)

model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
model.summary()

callbacks = [
    ModelCheckpoint(str(MODEL_PATH), monitor="val_loss", save_best_only=True, verbose=1),
    EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7, verbose=1),
]

print("\nStarting training...")
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)

if not MODEL_PATH.exists():
    model.save(MODEL_PATH)
print(f"\nSaved model: {MODEL_PATH.resolve()}")

print("\nEvaluating on all images in the separate test folder...")
test_loss, test_accuracy = model.evaluate(test_ds, verbose=1)
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")

print("\nGenerating test predictions...")
probabilities = model.predict(test_ds, verbose=1).ravel()
predictions = (probabilities >= 0.5).astype("int32")
print("\nConfusion matrix (rows=true [FAKE, REAL], columns=predicted [FAKE, REAL]):")
print(confusion_matrix(test_labels, predictions, labels=[0, 1]))
print("\nClassification report:")
print(
    classification_report(
        test_labels,
        predictions,
        labels=[0, 1],
        target_names=["FAKE", "REAL"],
        zero_division=0,
    )
)

print("\nDone. Sigmoid score represents P(REAL).")
