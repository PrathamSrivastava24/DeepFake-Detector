
import os
import numpy as np
from PIL import Image
from transformers import pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)

# 1. Dataset TEST path
DATASET_PATH = os.environ.get(
    "DEEPFAKE_DATASET_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "split_dataset"),
)

TEST_DIR = os.path.join(DATASET_PATH, "test")

REAL_DIR = os.path.join(TEST_DIR, "real")
AI_DIR = os.path.join(TEST_DIR, "fake")

# 2. Models
MODEL_NAMES = [
    "Organika/sdxl-detector",
    "Heem2/AI-vs-Real-Image-Detection",
    "haywoodsloan/ai-image-detector-deploy",
]

AI_LABELS = {
    "fake", "artificial", "ai", "ai image",
    "deepfake", "ai-generated", "generated"
}

EXTS = (".jpg", ".jpeg", ".png", ".webp")

# 3. Check dataset folders
if not os.path.isdir(REAL_DIR):
    raise FileNotFoundError(f"Real folder not found: {REAL_DIR}")

if not os.path.isdir(AI_DIR):
    raise FileNotFoundError(f"Fake folder not found: {AI_DIR}")


# 4. Load image paths
def list_images(folder):
    files = []

    for root, dirs, filenames in os.walk(folder):
        for filename in filenames:
            if filename.lower().endswith(EXTS):
                files.append(os.path.join(root, filename))

    return sorted(files)


real_files = list_images(REAL_DIR)
ai_files = list_images(AI_DIR)

if not real_files or not ai_files:
    raise SystemExit("No images found in Real or Fake test folders.")

print("========== TEST DATASET REPORT ==========")
print("Real images:", len(real_files))
print("Fake images:", len(ai_files))
print("Total images:", len(real_files) + len(ai_files))


# 5. Calculate AI probability
def ai_score(detector, image_path):
    with Image.open(image_path) as img:
        image = img.convert("RGB")

    predictions = detector(image, top_k=None)

    scores = [
        item["score"]
        for item in predictions
        if item["label"].strip().lower() in AI_LABELS
    ]

    if not scores:
        raise ValueError(
            f"No recognized AI label returned for {image_path}"
        )

    return sum(scores)


# 6. Evaluation metrics
def evaluate_scores(real_scores, ai_scores, threshold=0.5):

    y_true = np.array(
        [0] * len(real_scores) + [1] * len(ai_scores)
    )

    y_scores = np.concatenate([real_scores, ai_scores])

    y_pred = (y_scores >= threshold).astype(int)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0

    auc = roc_auc_score(y_true, y_scores)

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Specificity": specificity,
        "ROC-AUC": auc,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


# 7. Find best threshold
def best_threshold(real_scores, ai_scores):

    best_t = 0.5
    best_bal = 0

    for threshold in np.arange(0.05, 1.0, 0.05):

        real_correct = (real_scores < threshold).mean()
        ai_correct = (ai_scores >= threshold).mean()

        balanced_accuracy = (
            real_correct + ai_correct
        ) / 2

        if balanced_accuracy > best_bal:
            best_t = float(threshold)
            best_bal = balanced_accuracy

    return best_t, best_bal


# 8. Evaluate models
results = {}

for model_name in MODEL_NAMES:

    print("\n====================================")
    print("Loading model:", model_name)

    try:
        detector = pipeline(
            "image-classification",
            model=model_name
        )

        labels = list(detector.model.config.id2label.values())
        print("Model labels:", labels)

        normalized_labels = {
            label.strip().lower() for label in labels
        }

        if not normalized_labels.intersection(AI_LABELS):
            print("WARNING: AI label not recognized.")
            continue

        print("Testing REAL images...")

        real_scores = np.array([
            ai_score(detector, path) for path in real_files
        ])

        print("Testing FAKE images...")

        ai_scores = np.array([
            ai_score(detector, path) for path in ai_files
        ])

        results[model_name] = (real_scores, ai_scores)

        # Metrics at default threshold
        metrics = evaluate_scores(real_scores, ai_scores)

        threshold, balanced_acc = best_threshold(
            real_scores, ai_scores
        )

        print("\n---------- MODEL RESULTS ----------")

        for metric, value in metrics.items():
            if metric in ["TN", "FP", "FN", "TP"]:
                print(f"{metric}: {value}")
            else:
                print(f"{metric}: {value * 100:.2f}%")

        print(f"Best Threshold: {threshold:.2f}")
        print(f"Balanced Accuracy: {balanced_acc * 100:.2f}%")

    except Exception as error:
        print(f"Model skipped due to error: {error}")


# 9. Ensemble evaluation
if results:

    print("\n====================================")
    print("             ENSEMBLE")
    print("====================================")

    real_ensemble = np.mean(
        [scores[0] for scores in results.values()], axis=0
    )

    ai_ensemble = np.mean(
        [scores[1] for scores in results.values()], axis=0
    )

    metrics = evaluate_scores(real_ensemble, ai_ensemble)

    threshold, balanced_acc = best_threshold(
        real_ensemble, ai_ensemble
    )

    print("\n---------- ENSEMBLE RESULTS ----------")

    for metric, value in metrics.items():
        if metric in ["TN", "FP", "FN", "TP"]:
            print(f"{metric}: {value}")
        else:
            print(f"{metric}: {value * 100:.2f}%")

    print(f"Best Threshold: {threshold:.2f}")
    print(f"Balanced Accuracy: {balanced_acc * 100:.2f}%")

else:
    print("\nNo models were successfully evaluated.")
