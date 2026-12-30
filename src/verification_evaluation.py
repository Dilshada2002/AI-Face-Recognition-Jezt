
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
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
    "results/verification_evaluation_blocked"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------
# 2. Load evaluation embeddings
# --------------------------------

print("Loading blocked ArcFace embeddings...")

embeddings = np.load(EMBEDDING_PATH)
metadata = pd.read_csv(METADATA_PATH)

evaluation = metadata[
    (metadata["split"] == "evaluation") &
    (metadata["status"] == "Success")
].copy()

evaluation = evaluation.reset_index(drop=True)

indices = evaluation["embedding_index"].to_numpy(dtype=int)

X = embeddings[indices]
labels = evaluation["identity"].to_numpy()

print("Embedding shape:", embeddings.shape)
print("Evaluation embeddings:", len(X))
print("Evaluation identities:", len(np.unique(labels)))


# --------------------------------
# 3. Generate genuine and impostor pairs
# --------------------------------

scores = []
pair_labels = []

for i in range(len(X)):

    similarities = X[i + 1:] @ X[i]

    same_identity = (
        labels[i + 1:] == labels[i]
    )

    scores.extend(similarities.tolist())
    pair_labels.extend(
        same_identity.astype(int).tolist()
    )


scores = np.array(scores)
pair_labels = np.array(pair_labels)

genuine_count = np.sum(pair_labels == 1)
impostor_count = np.sum(pair_labels == 0)

print("\n========== PAIR STATISTICS ==========")
print("Total pairs:", len(scores))
print("Genuine pairs:", genuine_count)
print("Impostor pairs:", impostor_count)


# --------------------------------
# 4. ROC curve and AUC
# --------------------------------

fpr, tpr, thresholds = roc_curve(
    pair_labels,
    scores
)

roc_auc = auc(fpr, tpr)

fnr = 1 - tpr

eer_index = np.nanargmin(
    np.abs(fpr - fnr)
)

eer = (
    fpr[eer_index] + fnr[eer_index]
) / 2

eer_threshold = thresholds[eer_index]

print("\n========== VERIFICATION RESULTS ==========")
print("ROC-AUC:", round(roc_auc, 6))
print("Equal Error Rate:", round(eer, 6))
print("EER threshold:", round(float(eer_threshold), 6))


# --------------------------------
# 5. Precision-recall curve
# --------------------------------

precision, recall, pr_thresholds = precision_recall_curve(
    pair_labels,
    scores
)

average_precision = average_precision_score(
    pair_labels,
    scores
)

print(
    "Average Precision:",
    round(average_precision, 6)
)


# --------------------------------
# 6. Save pair scores
# --------------------------------

pair_results = pd.DataFrame({
    "similarity": scores,
    "genuine": pair_labels
})

pair_results.to_csv(
    OUTPUT_DIR / "verification_pair_scores.csv",
    index=False
)


# --------------------------------
# 7. Save metrics
# --------------------------------

metrics = pd.DataFrame([{
    "evaluation_images": len(X),
    "evaluation_identities": len(np.unique(labels)),
    "total_pairs": len(scores),
    "genuine_pairs": int(genuine_count),
    "impostor_pairs": int(impostor_count),
    "roc_auc": roc_auc,
    "equal_error_rate": eer,
    "eer_threshold": eer_threshold,
    "average_precision": average_precision
}])

metrics.to_csv(
    OUTPUT_DIR / "verification_metrics.csv",
    index=False
)


# --------------------------------
# 8. Plot ROC curve
# --------------------------------

plt.figure(figsize=(7, 6))

plt.plot(
    fpr,
    tpr,
    label=f"ArcFace ROC (AUC = {roc_auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random baseline"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ArcFace Verification ROC Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "roc_curve.png",
    dpi=300
)

plt.close()


# --------------------------------
# 9. Plot precision-recall curve
# --------------------------------

plt.figure(figsize=(7, 6))

plt.plot(
    recall,
    precision,
    label=f"Average Precision = {average_precision:.4f}"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("ArcFace Verification Precision-Recall Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "precision_recall_curve.png",
    dpi=300
)

plt.close()


# --------------------------------
# 10. Similarity distributions
# --------------------------------

plt.figure(figsize=(8, 6))

plt.hist(
    scores[pair_labels == 1],
    bins=50,
    alpha=0.6,
    density=True,
    label="Genuine pairs"
)

plt.hist(
    scores[pair_labels == 0],
    bins=50,
    alpha=0.6,
    density=True,
    label="Impostor pairs"
)

plt.xlabel("Cosine similarity")
plt.ylabel("Density")
plt.title("Genuine vs Impostor Similarity")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "similarity_distributions.png",
    dpi=300
)

plt.close()


# --------------------------------
# 11. Final summary
# --------------------------------

print("\n========== SAVED RESULTS ==========")
print("Output folder:", OUTPUT_DIR.resolve())
print("1. verification_metrics.csv")
print("2. verification_pair_scores.csv")
print("3. roc_curve.png")
print("4. precision_recall_curve.png")
print("5. similarity_distributions.png")

print("\nVerification evaluation completed.")
