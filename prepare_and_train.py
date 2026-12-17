"""
Download a balanced face-swap deepfake dataset (Sowaiba01/Deepfake, MIT license),
split by pair-index (preventing train/val/test leakage) into:
    split_dataset/train/{real,fake}
    split_dataset/val/{real,fake}
    split_dataset/test/{real,fake}
and train the EfficientNetB0 detector saved to tmp_checkpoint/best_model.keras.

Usage:
    python prepare_and_train.py
    python prepare_and_train.py --train-per-class 500 --val-per-class 100 --test-per-class 100
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path

import numpy as np
import requests
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, confusion_matrix

REPO_ID = "Sowaiba01/Deepfake"
BASE_URL = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main"
TOTAL_AVAILABLE = 5426

DATASET_DIR = Path("split_dataset")
CHECKPOINT_DIR = Path("tmp_checkpoint")
MODEL_PATH = CHECKPOINT_DIR / "best_model.keras"

IMAGE_SIZE = 128
BATCH_SIZE = 16
SEED = 42
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def count_images(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)


def dataset_ready(train_target: int, val_target: int, test_target: int) -> bool:
    checks = [
        (DATASET_DIR / "train" / "real", train_target),
        (DATASET_DIR / "train" / "fake", train_target),
        (DATASET_DIR / "val" / "real", val_target),
        (DATASET_DIR / "val" / "fake", val_target),
        (DATASET_DIR / "test" / "real", test_target),
        (DATASET_DIR / "test" / "fake", test_target),
    ]
    return all(count_images(folder) >= target for folder, target in checks)


def _download_one(session: requests.Session, cls: str, idx: int, out_path: Path) -> bool:
    if out_path.is_file() and out_path.stat().st_size > 0:
        return True
    url = f"{BASE_URL}/{cls}/{cls}_{idx:05d}.jpg"
    try:
        resp = session.get(url, timeout=20)
        resp.raise_for_status()
        img = Image.open(BytesIO(resp.content)).convert("RGB")
        img.save(out_path, quality=95)
        return True
    except Exception:
        return False


def prepare_dataset(train_per_class: int, val_per_class: int, test_per_class: int) -> None:
    if dataset_ready(train_per_class, val_per_class, test_per_class):
        print(f"Dataset already present under '{DATASET_DIR.resolve()}'; skipping download.")
        return

    for split in ("train", "val", "test"):
        for cls in ("real", "fake"):
            (DATASET_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    total_needed = train_per_class + val_per_class + test_per_class
    if total_needed > TOTAL_AVAILABLE:
        raise ValueError(f"Requested {total_needed} pairs, max available is {TOTAL_AVAILABLE}.")

    rng = np.random.default_rng(SEED)
    indices = rng.permutation(TOTAL_AVAILABLE)[:total_needed].tolist()

    split_ranges = [
        ("train", indices[:train_per_class]),
        ("val", indices[train_per_class : train_per_class + val_per_class]),
        ("test", indices[train_per_class + val_per_class :]),
    ]

    print(f"Downloading {total_needed} paired real/fake face images from '{REPO_ID}'...")
    tasks = []
    with requests.Session() as session:
        with ThreadPoolExecutor(max_workers=12) as pool:
            for split_name, idxs in split_ranges:
                for idx in idxs:
                    for cls in ("real", "fake"):
                        out_path = DATASET_DIR / split_name / cls / f"{cls}_{idx:05d}.jpg"
                        tasks.append((split_name, cls, pool.submit(_download_one, session, cls, idx, out_path)))

            done_counts = {s: {"real": 0, "fake": 0} for s, _ in split_ranges}
            for split_name, cls, fut in tasks:
                if fut.result():
                    done_counts[split_name][cls] += 1

    for split_name, _ in split_ranges:
        print(
            f"  {split_name:5s}: real={done_counts[split_name]['real']}, "
            f"fake={done_counts[split_name]['fake']}"
        )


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


def decode_image(path, label):
    def _load_pil(p):
        p_str = p.numpy().decode("utf-8")
        with Image.open(p_str) as img:
            arr = np.asarray(img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE)), dtype=np.float32)
        return arr / 255.0

    image = tf.py_function(_load_pil, [path], tf.float32)
    image.set_shape([IMAGE_SIZE, IMAGE_SIZE, 3])
    return image, tf.cast(label, tf.float32)


def augment_image(image, label):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.08)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, label


def make_dataset(paths, labels, training: bool = False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(decode_image, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.map(augment_image, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def build_and_train(epochs_head: int, epochs_finetune: int) -> None:
    tf.keras.utils.set_random_seed(SEED)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    train_paths, train_labels = list_split("train")
    val_paths, val_labels = list_split("val")
    test_paths, test_labels = list_split("test")

    print(
        f"\nSplit counts -> train: {len(train_paths)}, val: {len(val_paths)}, test: {len(test_paths)}"
    )
    print("Class mapping: fake=0, real=1 (sigmoid output = P(REAL))")

    train_ds = make_dataset(train_paths, train_labels, training=True)
    val_ds = make_dataset(val_paths, val_labels, training=False)
    test_ds = make_dataset(test_paths, test_labels, training=False)

    print("\nBuilding ImageNet-pretrained EfficientNetB0 model...")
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

    print(f"\nPhase 1: Training classification head ({epochs_head} epochs)...")
    model.compile(
        optimizer=Adam(learning_rate=3e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_head, callbacks=callbacks)

    if epochs_finetune > 0:
        print(f"\nPhase 2: Fine-tuning top backbone layers ({epochs_finetune} epochs)...")
        backbone.trainable = True
        for layer in backbone.layers[:-60]:
            layer.trainable = False
        model.compile(
            optimizer=Adam(learning_rate=5e-5),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )
        model.fit(
            train_ds, validation_data=val_ds, epochs=epochs_finetune, callbacks=callbacks
        )

    if not MODEL_PATH.exists():
        model.save(MODEL_PATH)

    best_model = tf.keras.models.load_model(str(MODEL_PATH))
    print("\nEvaluating best checkpoint on test split...")
    test_loss, test_acc = best_model.evaluate(test_ds, verbose=1)
    print(f"Test loss: {test_loss:.4f} | Test accuracy: {test_acc:.4f}")

    probs = best_model.predict(test_ds, verbose=0).ravel()
    preds = (probs >= 0.5).astype(int)
    print("\nConfusion Matrix (rows=true [FAKE, REAL], cols=pred [FAKE, REAL]):")
    print(confusion_matrix(test_labels, preds, labels=[0, 1]))
    print("\nClassification Report:")
    print(
        classification_report(
            test_labels, preds, labels=[0, 1], target_names=["FAKE", "REAL"], zero_division=0
        )
    )
    print(f"Saved trained model to: {MODEL_PATH.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Prepare dataset and train DeepFake model.")
    parser.add_argument("--train-per-class", type=int, default=800)
    parser.add_argument("--val-per-class", type=int, default=150)
    parser.add_argument("--test-per-class", type=int, default=150)
    parser.add_argument("--epochs-head", type=int, default=6)
    parser.add_argument("--epochs-finetune", type=int, default=6)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()

    prepare_dataset(args.train_per_class, args.val_per_class, args.test_per_class)
    if args.download_only:
        tf.keras.applications.EfficientNetB0(
            include_top=False,
            weights="imagenet",
            input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
            pooling="avg",
        )
        print("Download and weight caching complete.")
        return
    build_and_train(args.epochs_head, args.epochs_finetune)


if __name__ == "__main__":
    main()
