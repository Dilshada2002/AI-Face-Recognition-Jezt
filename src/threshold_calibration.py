
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import roc_curve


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
    "results/threshold_calibration_blocked"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------
# 2. Load embeddings and metadata
# --------------------------------

print("Loading blocked ArcFace embeddings...")

embeddings = np.load(EMBEDDING_PATH)
metadata = pd.read_csv(METADATA_PATH)

successful = metadata[
    metadata["status"] == "Success"
].copy()

train = successful[
    successful["split"] == "train"
].copy()

evaluation = successful[
    successful["split"] == "evaluation"
].copy()

X_train = embeddings[
    train["embedding_index"].to_numpy(dtype=int)
]

X_eval = embeddings[
    evaluation["embedding_index"].to_numpy(dtype=int)
]

y_train = train["identity"].to_numpy()
y_eval = evaluation["identity"].to_numpy()

print("Training embeddings:", len(X_train))
print("Evaluation embeddings:", len(X_eval))


# --------------------------------
# 3. Generate training pairs
# --------------------------------

print("\nGenerating training pairs...")

train_scores = []
train_pair_labels = []

for i in range(len(X_train)):

    similarities = X_train[i + 1:] @ X_train[i]

    same_identity = (
        y_train[i + 1:] == y_train[i]
    )

    train_scores.extend(similarities.tolist())

    train_pair_labels.extend(
        same_identity.astype(int).tolist()
    )

train_scores = np.asarray(train_scores)
train_pair_labels = np.asarray(train_pair_labels)

print("Training pairs:", len(train_scores))
print(
    "Genuine training pairs:",
    np.sum(train_pair_labels == 1)
)
print(
    "Impostor training pairs:",
    np.sum(train_pair_labels == 0)
)


# --------------------------------
# 4. Select threshold using training data
# --------------------------------

fpr, tpr, thresholds = roc_curve(
    train_pair_labels,
    train_scores
)

fnr = 1 - tpr

eer_index = np.nanargmin(
    np.abs(fpr - fnr)
)

selected_threshold = float(
    thresholds[eer_index]
)

training_eer = float(
    (fpr[eer_index] + fnr[eer_index]) / 2
)

print("\n========== TRAINING CALIBRATION ==========")
print("Selected threshold:", selected_threshold)
print("Training EER:", training_eer)


# --------------------------------
# 5. Generate evaluation pairs
# --------------------------------

print("\nGenerating evaluation pairs...")

eval_scores = []
eval_pair_labels = []

for i in range(len(X_eval)):

    similarities = X_eval[i + 1:] @ X_eval[i]

    same_identity = (
        y_eval[i + 1:] == y_eval[i]
    )

    eval_scores.extend(similarities.tolist())

    eval_pair_labels.extend(
        same_identity.astype(int).tolist()
    )

eval_scores = np.asarray(eval_scores)
eval_pair_labels = np.asarray(eval_pair_labels)


# --------------------------------
# 6. Apply fixed training threshold
# --------------------------------

predicted_genuine = (
    eval_scores >= selected_threshold
).astype(int)

true_genuine = eval_pair_labels

true_positive = np.sum(
    (predicted_genuine == 1) &
    (true_genuine == 1)
)

false_negative = np.sum(
    (predicted_genuine == 0) &
    (true_genuine == 1)
)

true_negative = np.sum(
    (predicted_genuine == 0) &
    (true_genuine == 0)
)

false_positive = np.sum(
    (predicted_genuine == 1) &
    (true_genuine == 0)
)

far = (
    false_positive /
    (false_positive + true_negative)
)

frr = (
    false_negative /
    (false_negative + true_positive)
)

verification_accuracy = (
    true_positive + true_negative
) / len(true_genuine)


# --------------------------------
# 7. Print evaluation results
# --------------------------------

print("\n========== EVALUATION RESULTS ==========")

print("Fixed threshold:", round(selected_threshold, 6))

print("True positives:", int(true_positive))
print("False negatives:", int(false_negative))
print("True negatives:", int(true_negative))
print("False positives:", int(false_positive))

print("False Acceptance Rate:", round(far, 6))
print("False Rejection Rate:", round(frr, 6))
print(
    "Pair classification accuracy:",
    round(verification_accuracy, 6)
)


# --------------------------------
# 8. Save results
# --------------------------------

summary = pd.DataFrame([{
    "training_images": len(X_train),
    "evaluation_images": len(X_eval),
    "training_pairs": len(train_scores),
    "evaluation_pairs": len(eval_scores),
    "selected_threshold": selected_threshold,
    "training_eer": training_eer,
    "true_positive": int(true_positive),
    "false_negative": int(false_negative),
    "true_negative": int(true_negative),
    "false_positive": int(false_positive),
    "evaluation_far": far,
    "evaluation_frr": frr,
    "evaluation_pair_accuracy": verification_accuracy
}])

summary.to_csv(
    OUTPUT_DIR / "threshold_calibration_summary.csv",
    index=False
)

evaluation_pairs = pd.DataFrame({
    "similarity": eval_scores,
    "actual_genuine": true_genuine,
    "predicted_genuine": predicted_genuine
})

evaluation_pairs.to_csv(
    OUTPUT_DIR / "threshold_evaluation_pairs.csv",
    index=False
)

print("\n========== SAVED FILES ==========")
print("Output folder:", OUTPUT_DIR.resolve())
print("1. threshold_calibration_summary.csv")
print("2. threshold_evaluation_pairs.csv")

print("\nThreshold calibration completed.")
