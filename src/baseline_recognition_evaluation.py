
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

from sklearn.metrics.pairwise import cosine_similarity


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
    "results/baseline_evaluation_blocked"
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

metadata["embedding_index"] = (
    metadata["embedding_index"].astype(int)
)

successful = metadata[
    metadata["status"] == "Success"
].copy()

print("Embedding shape:", embeddings.shape)
print("Successful embeddings:", len(successful))


# --------------------------------
# 3. Separate training and evaluation
# --------------------------------

train = successful[
    successful["split"] == "train"
].copy()

evaluation = successful[
    successful["split"] == "evaluation"
].copy()

print("\nTraining embeddings:", len(train))
print("Evaluation embeddings:", len(evaluation))


# --------------------------------
# 4. Get embedding arrays
# --------------------------------

X_train = embeddings[
    train["embedding_index"].to_numpy()
]

X_eval = embeddings[
    evaluation["embedding_index"].to_numpy()
]

y_train = train["identity"].to_numpy()
y_eval = evaluation["identity"].to_numpy()


# --------------------------------
# 5. Build identity prototypes
# --------------------------------

identities = sorted(
    train["identity"].unique()
)

prototypes = []

for identity in identities:

    identity_embeddings = X_train[
        y_train == identity
    ]

    prototype = identity_embeddings.mean(axis=0)

    norm = np.linalg.norm(prototype)

    if norm == 0:
        raise ValueError(
            f"Invalid prototype for {identity}"
        )

    prototype = prototype / norm

    prototypes.append(prototype)

prototypes = np.array(
    prototypes,
    dtype=np.float32
)

print("\nIdentity prototypes created:", len(prototypes))

for identity in identities:

    count = np.sum(y_train == identity)

    print(f"{identity}: {count} training embeddings")


# --------------------------------
# 6. Calculate cosine similarities
# --------------------------------

similarity_matrix = cosine_similarity(
    X_eval,
    prototypes
)

best_indices = np.argmax(
    similarity_matrix,
    axis=1
)

y_pred = np.array(identities)[best_indices]

best_scores = np.max(
    similarity_matrix,
    axis=1
)


# --------------------------------
# 7. Calculate evaluation metrics
# --------------------------------

accuracy = accuracy_score(
    y_eval,
    y_pred
)

balanced_accuracy = balanced_accuracy_score(
    y_eval,
    y_pred
)

precision, recall, f1, _ = (
    precision_recall_fscore_support(
        y_eval,
        y_pred,
        labels=identities,
        average="macro",
        zero_division=0
    )
)

print("\n========== BASELINE RESULTS ==========")

print("Accuracy:", round(accuracy, 4))
print(
    "Balanced accuracy:",
    round(balanced_accuracy, 4)
)
print("Macro precision:", round(precision, 4))
print("Macro recall:", round(recall, 4))
print("Macro F1-score:", round(f1, 4))

print("\nClassification report:")

print(
    classification_report(
        y_eval,
        y_pred,
        labels=identities,
        zero_division=0
    )
)


# --------------------------------
# 8. Confusion matrix
# --------------------------------

cm = confusion_matrix(
    y_eval,
    y_pred,
    labels=identities
)

cm_df = pd.DataFrame(
    cm,
    index=identities,
    columns=identities
)

cm_df.to_csv(
    OUTPUT_DIR / "confusion_matrix.csv"
)

print("\nConfusion matrix:")
print(cm_df)


# --------------------------------
# 9. Save individual predictions
# --------------------------------

results = evaluation[
    ["path", "identity", "split"]
].copy()

results["predicted_identity"] = y_pred
results["correct"] = y_eval == y_pred
results["best_similarity"] = best_scores

for i, identity in enumerate(identities):

    results[f"similarity_{identity}"] = (
        similarity_matrix[:, i]
    )

results.to_csv(
    OUTPUT_DIR / "evaluation_predictions.csv",
    index=False
)


# --------------------------------
# 10. Per-identity accuracy
# --------------------------------

per_identity = []

for identity in identities:

    mask = y_eval == identity

    total = np.sum(mask)

    correct = np.sum(
        y_pred[mask] == identity
    )

    per_identity.append({
        "identity": identity,
        "total_evaluation": int(total),
        "correct": int(correct),
        "accuracy": (
            correct / total if total else 0
        )
    })

per_identity_df = pd.DataFrame(
    per_identity
)

per_identity_df.to_csv(
    OUTPUT_DIR / "per_identity_accuracy.csv",
    index=False
)

print("\nPer-identity accuracy:")
print(
    per_identity_df.to_string(index=False)
)


# --------------------------------
# 11. Save summary
# --------------------------------

summary = pd.DataFrame([{
    "evaluation_samples": len(y_eval),
    "training_samples": len(y_train),
    "number_of_identities": len(identities),
    "accuracy": accuracy,
    "balanced_accuracy": balanced_accuracy,
    "macro_precision": precision,
    "macro_recall": recall,
    "macro_f1": f1
}])

summary.to_csv(
    OUTPUT_DIR / "baseline_summary.csv",
    index=False
)


# --------------------------------
# 12. Final output
# --------------------------------

print("\n========== SAVED RESULTS ==========")

print("Output folder:", OUTPUT_DIR.resolve())

print("1. baseline_summary.csv")
print("2. confusion_matrix.csv")
print("3. evaluation_predictions.csv")
print("4. per_identity_accuracy.csv")

print("\nBaseline evaluation completed.")
