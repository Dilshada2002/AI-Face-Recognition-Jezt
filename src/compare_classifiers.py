
import pandas as pd
from pathlib import Path


# --------------------------------
# 1. File paths
# --------------------------------

BASELINE_PATH = Path(
    "results/baseline_evaluation_blocked/baseline_summary.csv"
)

ADAPTED_PATH = Path(
    "results/adapted_classifier_blocked/adapted_classifier_summary.csv"
)

OUTPUT_DIR = Path(
    "results/classifier_comparison_blocked"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------
# 2. Load summary files
# --------------------------------

print("Loading model summaries...")

baseline = pd.read_csv(BASELINE_PATH)
adapted = pd.read_csv(ADAPTED_PATH)

print("\nBaseline summary:")
print(baseline.to_string(index=False))

print("\nAdapted classifier summary:")
print(adapted.to_string(index=False))


# --------------------------------
# 3. Build comparison table
# --------------------------------

comparison = pd.DataFrame([
    {
        "model": "ArcFace Prototype Classifier",

        "training_images": baseline[
            "training_samples"
        ].iloc[0],

        "evaluation_images": baseline[
            "evaluation_samples"
        ].iloc[0],

        "accuracy": baseline[
            "accuracy"
        ].iloc[0],

        "balanced_accuracy": baseline[
            "balanced_accuracy"
        ].iloc[0]
    },

    {
        "model": "Linear SVM on Frozen ArcFace Embeddings",

        "training_images": adapted[
            "training_images"
        ].iloc[0],

        "evaluation_images": adapted[
            "evaluation_images"
        ].iloc[0],

        "accuracy": adapted[
            "accuracy"
        ].iloc[0],

        "balanced_accuracy": adapted[
            "balanced_accuracy"
        ].iloc[0]
    }
])


# --------------------------------
# 4. Calculate differences
# --------------------------------

baseline_accuracy = comparison.loc[
    0, "accuracy"
]

adapted_accuracy = comparison.loc[
    1, "accuracy"
]

comparison["accuracy_difference_vs_baseline"] = [
    0.0,
    adapted_accuracy - baseline_accuracy
]


# --------------------------------
# 5. Display results
# --------------------------------

print("\n========== MODEL COMPARISON ==========")

print(
    comparison.to_string(index=False)
)


# --------------------------------
# 6. Save comparison
# --------------------------------

comparison.to_csv(
    OUTPUT_DIR / "classifier_comparison.csv",
    index=False
)

print("\nComparison saved successfully.")

print(
    "Output folder:",
    OUTPUT_DIR.resolve()
)

print("\nClassifier comparison completed.")
