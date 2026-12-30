
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)


# --------------------------------
# 1. Configuration
# --------------------------------

EMBEDDING_PATH = Path(
    "results/arcface_embeddings_blocked/full_embeddings.npy"
)

METADATA_PATH = Path(
    "results/arcface_embeddings_blocked/full_metadata.csv"
)

OUTPUT_DIR = Path(
    "results/adapted_classifier_blocked"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------
# 2. Load embeddings and metadata
# --------------------------------

print("Loading ArcFace embeddings...")

embeddings = np.load(EMBEDDING_PATH)
metadata = pd.read_csv(METADATA_PATH)

successful_metadata = metadata[
    metadata["status"] == "Success"
].copy()

successful_metadata = successful_metadata.sort_values(
    "embedding_index"
).reset_index(drop=True)

assert len(embeddings) == len(successful_metadata)

assert np.array_equal(
    successful_metadata["embedding_index"].to_numpy(),
    np.arange(len(embeddings))
)

print("Embedding shape:", embeddings.shape)


# --------------------------------
# 3. Separate training and evaluation
# --------------------------------

train_mask = (
    successful_metadata["split"].to_numpy() == "train"
)

eval_mask = (
    successful_metadata["split"].to_numpy() == "evaluation"
)

X_train = embeddings[train_mask]
X_eval = embeddings[eval_mask]

y_train = successful_metadata.loc[
    train_mask, "identity"
].to_numpy()

y_eval = successful_metadata.loc[
    eval_mask, "identity"
].to_numpy()

print("\nTraining embeddings:", len(X_train))
print("Evaluation embeddings:", len(X_eval))
print("Training identities:", sorted(set(y_train)))


# --------------------------------
# 4. Train Linear SVM
# --------------------------------

print("\nTraining Linear SVM...")

classifier = SVC(
    kernel="linear",
    C=1.0,
    class_weight="balanced",
    random_state=42
)

classifier.fit(X_train, y_train)

print("Training completed.")


# --------------------------------
# 5. Predict evaluation identities
# --------------------------------

print("\nEvaluating on untouched evaluation data...")

predictions = classifier.predict(X_eval)


# --------------------------------
# 6. Calculate evaluation metrics
# --------------------------------

accuracy = accuracy_score(y_eval, predictions)

balanced_accuracy = balanced_accuracy_score(
    y_eval, predictions
)

print("\n========== ADAPTED CLASSIFIER RESULTS ==========")

print("Accuracy:", accuracy)
print("Balanced accuracy:", balanced_accuracy)

print("\nClassification report:")

print(
    classification_report(
        y_eval,
        predictions,
        zero_division=0
    )
)


# --------------------------------
# 7. Save confusion matrix
# --------------------------------

labels = sorted(set(y_train) | set(y_eval))

matrix = confusion_matrix(
    y_eval,
    predictions,
    labels=labels
)

matrix_df = pd.DataFrame(
    matrix,
    index=labels,
    columns=labels
)

matrix_df.to_csv(
    OUTPUT_DIR / "adapted_confusion_matrix.csv"
)


# --------------------------------
# 8. Save evaluation predictions
# --------------------------------

prediction_df = successful_metadata.loc[
    eval_mask,
    ["identity", "path"]
].copy()

# Extract filename from the path column
prediction_df["filename"] = prediction_df[
    "path"
].apply(lambda x: Path(x).name)

prediction_df["predicted_identity"] = predictions

prediction_df["correct"] = (
    prediction_df["identity"] ==
    prediction_df["predicted_identity"]
)

prediction_df.to_csv(
    OUTPUT_DIR / "adapted_evaluation_predictions.csv",
    index=False
)


# --------------------------------
# 9. Save summary
# --------------------------------

summary = pd.DataFrame([{
    "model": "Linear SVM on frozen ArcFace embeddings",
    "training_images": len(X_train),
    "evaluation_images": len(X_eval),
    "accuracy": accuracy,
    "balanced_accuracy": balanced_accuracy,
    "kernel": "linear",
    "C": 1.0,
    "class_weight": "balanced"
}])

summary.to_csv(
    OUTPUT_DIR / "adapted_classifier_summary.csv",
    index=False
)


# --------------------------------
# 10. Save trained classifier
# --------------------------------

joblib.dump(
    classifier,
    OUTPUT_DIR / "linear_svm_classifier.joblib"
)


# --------------------------------
# 11. Completion
# --------------------------------

print("\n========== SAVED FILES ==========")

print("Output folder:", OUTPUT_DIR.resolve())

print("1. adapted_confusion_matrix.csv")
print("2. adapted_evaluation_predictions.csv")
print("3. adapted_classifier_summary.csv")
print("4. linear_svm_classifier.joblib")

print("\nAdapted classifier training completed.")
