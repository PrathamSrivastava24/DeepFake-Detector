"""
Extract a balanced subset from a Kaggle deepfake dataset archive
(manjilkarki/deepfake-and-real-images) into split_dataset/
and train EfficientNetB0 -> tmp_checkpoint/best_model.keras.
"""

import argparse
from io import BytesIO
from pathlib import Path
import shutil
import zipfile

import cv2
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, confusion_matrix

import os
ZIP_PATH = Path(os.environ.get("KAGGLE_DATASET_ZIP", "Dataset.zip"))
DATASET_DIR = Path("split_dataset")
CHECKPOINT_DIR = Path("tmp_checkpoint")
MODEL_PATH = CHECKPOINT_DIR / "best_model.keras"

IMAGE_SIZE = 128
BATCH_SIZE = 32
SEED = 42
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def extract_balanced(zip_path: Path, train_n: int, val_n: int, test_n: int) -> None:
    if not zip_path.is_file():
        raise SystemExit(f"Dataset zip not found: {zip_path}")

    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)

    split_map = [
        ("Train", "train", train_n),
        ("Validation", "val", val_n),
        ("Test", "test", test_n),
    ]

    rng = np.random.default_rng(SEED)
    print(f"Extracting balanced subset from {zip_path}...")

    with zipfile.ZipFile(zip_path, "r") as zf:
        all_names = zf.namelist()
        for src_split, dst_split, n_per_class in split_map:
            for src_cls, dst_cls in (("Fake", "fake"), ("Real", "real")):
                prefix = f"{src_split}/{src_cls}/"
                candidates = [
                    n for n in all_names
                    if n.startswith(prefix) and not n.endswith("/")
                    and Path(n).suffix.lower() in EXTENSIONS
                ]
                chosen = rng.choice(candidates, size=min(n_per_class, len(candidates)), replace=False)
                out_dir = DATASET_DIR / dst_split / dst_cls
                out_dir.mkdir(parents=True, exist_ok=True)
                for i, member in enumerate(chosen):
                    out_file = out_dir / f"{dst_cls}_{i:05d}{Path(member).suffix.lower()}"
                    with zf.open(member) as src, open(out_file, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                print(f"  {dst_split:5s}/{dst_cls:4s}: {len(chosen)} images")


def list_split(split: str):
    paths, labels = [], []
    for label_val, cls in ((0, "fake"), (1, "real")):
        folder = DATASET_DIR / split / cls
        files = sorted(
            p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS
        )
        for p in files:
            paths.append(str(p))
            labels.append(label_val)
    return paths, labels


def decode_image(path, label, augment=False):
    def _load(p):
        p_str = p.numpy().decode("utf-8")
        with Image.open(p_str) as img:
            rgb = img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
        arr = np.asarray(rgb, dtype=np.uint8)
        if augment:
            if np.random.random() < 0.5:
                arr = np.ascontiguousarray(arr[:, ::-1, :])
            # Light JPEG compression augmentation so low-res/compressed real images stay accurate
            if np.random.random() < 0.35:
                q = int(np.random.randint(45, 95))
                ok, enc = cv2.imencode(".jpg", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
                if ok:
                    arr = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        return arr.astype(np.float32) / 255.0

    image = tf.py_function(_load, [path], tf.float32)
    image.set_shape([IMAGE_SIZE, IMAGE_SIZE, 3])
    return image, tf.cast(label, tf.float32)


def make_dataset(paths, labels, training: bool = False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, l: decode_image(p, l, augment=training), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def train_model(epochs_head: int, epochs_finetune: int) -> None:
    tf.keras.utils.set_random_seed(SEED)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    train_paths, train_labels = list_split("train")
    val_paths, val_labels = list_split("val")
    test_paths, test_labels = list_split("test")

    print(f"\nSplit counts -> train: {len(train_paths)}, val: {len(val_paths)}, test: {len(test_paths)}")
    print("Class mapping: fake=0, real=1 (sigmoid output = P(REAL))")

    train_ds = make_dataset(train_paths, train_labels, training=True)
    val_ds = make_dataset(val_paths, val_labels, training=False)
    test_ds = make_dataset(test_paths, test_labels, training=False)

    print("\nBuilding ImageNet-pretrained EfficientNetB0...")
    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        pooling="avg",
    )
    backbone.trainable = False

    inputs = layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), name="normalized_rgb_image")
    x = layers.Rescaling(255.0, name="restore_0_255")(inputs)
    x = backbone(x, training=False)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="real_probability")(x)
    model = Model(inputs, outputs)

    callbacks = [
        ModelCheckpoint(str(MODEL_PATH), monitor="val_loss", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7, verbose=1),
    ]

    print(f"\nPhase 1: Training head ({epochs_head} epochs)...")
    model.compile(optimizer=Adam(learning_rate=3e-4), loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_head, callbacks=callbacks)

    print(f"\nPhase 2: Fine-tuning top layers ({epochs_finetune} epochs)...")
    backbone.trainable = True
    for layer in backbone.layers[:-80]:
        layer.trainable = False
    model.compile(optimizer=Adam(learning_rate=5e-5), loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_finetune, callbacks=callbacks)

    best_model = tf.keras.models.load_model(str(MODEL_PATH))
    print("\nEvaluating best checkpoint on Kaggle test split...")
    test_loss, test_acc = best_model.evaluate(test_ds, verbose=1)
    print(f"Test loss: {test_loss:.4f} | Test accuracy: {test_acc:.4f}")

    probs = best_model.predict(test_ds, verbose=0).ravel()
    preds = (probs >= 0.5).astype(int)
    print("\nConfusion Matrix (rows=true [FAKE, REAL], cols=pred [FAKE, REAL]):")
    print(confusion_matrix(test_labels, preds, labels=[0, 1]))
    print("\nClassification Report:")
    print(classification_report(test_labels, preds, labels=[0, 1], target_names=["FAKE", "REAL"], zero_division=0))
    print(f"Saved trained model to: {MODEL_PATH.resolve()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip-path", type=Path, default=ZIP_PATH)
    parser.add_argument("--train-per-class", type=int, default=4000)
    parser.add_argument("--val-per-class", type=int, default=800)
    parser.add_argument("--test-per-class", type=int, default=500)
    parser.add_argument("--epochs-head", type=int, default=4)
    parser.add_argument("--epochs-finetune", type=int, default=6)
    parser.add_argument("--skip-extract", action="store_true")
    args = parser.parse_args()

    if not args.skip_extract:
        extract_balanced(args.zip_path, args.train_per_class, args.val_per_class, args.test_per_class)
    train_model(args.epochs_head, args.epochs_finetune)


if __name__ == "__main__":
    main()
