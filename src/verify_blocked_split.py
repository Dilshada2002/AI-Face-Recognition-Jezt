import pandas as pd
from pathlib import Path

manifest = Path(
    "results/dataset_split_manifest_blocked.csv"
)

df = pd.read_csv(manifest)

print("TEMPORAL GAP VERIFICATION")
print("=" * 60)

for identity, group in df.groupby("identity"):

    train = sorted(
        group.loc[
            group["split"] == "train",
            "frame_number"
        ].astype(int).unique()
    )

    evaluation = sorted(
        group.loc[
            group["split"] == "evaluation",
            "frame_number"
        ].astype(int).unique()
    )

    if not train or not evaluation:
        print(identity, "MISSING SPLIT")
        continue

    minimum_gap = min(
        abs(t - e)
        for t in train
        for e in evaluation
    )

    print(
        f"{identity:10s} | "
        f"Nearest frame gap: {minimum_gap}"
    )

print("\nVerification completed.")