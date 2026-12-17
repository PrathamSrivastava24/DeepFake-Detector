import csv
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = Path("tmp_checkpoint/best_model.keras")
if not MODEL_PATH.is_file():
    raise SystemExit(
        f"Model not found at {MODEL_PATH}. Run 'python prepare_and_train.py' first."
    )

# Prefer split_dataset/test, fallback to prepared_dataset
TEST_ROOT = Path("split_dataset/test")
if not TEST_ROOT.is_dir():
    TEST_ROOT = Path("prepared_dataset")

if not TEST_ROOT.is_dir():
    raise SystemExit(
        "No evaluation dataset found (expected 'split_dataset/test' or 'prepared_dataset')."
    )

model = tf.keras.models.load_model(str(MODEL_PATH), compile=False)

results = []
EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

for label in ["fake", "real"]:
    folder = TEST_ROOT / label
    if not folder.is_dir():
        continue

    for path in sorted(folder.glob("*")):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue

        image = Image.open(path).convert("RGB").resize((128, 128))
        x = np.asarray(image, dtype=np.float32) / 255.0
        x = np.expand_dims(x, axis=0)

        real_score = float(model.predict(x, verbose=0)[0][0])
        prediction = "real" if real_score >= 0.5 else "fake"

        results.append({
            "Image": path.name,
            "Actual": label,
            "Real%": round(real_score * 100, 2),
            "Fake%": round((1 - real_score) * 100, 2),
            "Prediction": prediction,
            "Correct": prediction == label,
        })

if not results:
    raise SystemExit(f"No images found under {TEST_ROOT}/fake or {TEST_ROOT}/real.")

with open("tensorflow_results.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

correct = sum(r["Correct"] for r in results)

print("\n===== TENSORFLOW FINAL REPORT =====")
print("Dataset:", TEST_ROOT)
print("Total:", len(results))
print("Correct:", correct)
print("Incorrect:", len(results) - correct)
print("Accuracy:", round(correct / len(results) * 100, 2), "%")

for label in ["fake", "real"]:
    subset = [r for r in results if r["Actual"] == label]
    if subset:
        hits = sum(r["Correct"] for r in subset)
        print(label.upper(), ":", hits, "/", len(subset), "correct")

print("CSV saved: tensorflow_results.csv")
