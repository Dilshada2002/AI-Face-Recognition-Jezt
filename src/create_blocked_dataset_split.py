
from pathlib import Path

import numpy as np
import pandas as pd


# ==================================================
# 1. CONFIGURATION
# ==================================================

INPUT_FILE = Path("results/dataset_split_manifest.csv")

OUTPUT_FILE = Path(
    "results/dataset_split_manifest_blocked.csv"
)

SUMMARY_FILE = Path(
    "results/blocked_split_summary.csv"
)

BLOCK_SIZE = 30
GAP_SIZE = 5

TRAIN_RATIO = 0.80
RANDOM_SEED = 42

HIGH_QUALITY_LABELS = {"high_quality"}


# ==================================================
# 2. LOAD ORIGINAL MANIFEST
# ==================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Original manifest not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

required_columns = {
    "path",
    "identity",
    "quality",
    "frame_number",
    "sha256",
    "group_id",
}

missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing columns: {sorted(missing_columns)}"
    )

original_total = len(df)

print("Original manifest rows:", original_total)


# ==================================================
# 3. FILTER HIGH-QUALITY IMAGES
# ==================================================

df["quality_key"] = (
    df["quality"]
    .astype(str)
    .str.strip()
    .str.lower()
)

df["frame_number"] = pd.to_numeric(
    df["frame_number"],
    errors="coerce"
)

df = df[
    df["quality_key"].isin(HIGH_QUALITY_LABELS)
].copy()

df = df.dropna(
    subset=["frame_number", "identity", "group_id"]
)

df["frame_number"] = (
    df["frame_number"].astype(int)
)

print("\nHigh-quality images:", len(df))
print("Identities:", df["identity"].nunique())


# ==================================================
# 4. CREATE CONTIGUOUS FRAME BLOCKS
# ==================================================

df["block_number"] = (
    df["frame_number"] // BLOCK_SIZE
)

df["block_id"] = (
    df["identity"].astype(str)
    + "_block_"
    + df["block_number"].astype(str)
)

print("\nBlock size:", BLOCK_SIZE)


# ==================================================
# 5. ASSIGN BLOCKS TO TRAIN / EVALUATION
# ==================================================

rng = np.random.default_rng(RANDOM_SEED)

block_records = []

for identity, identity_df in df.groupby("identity"):

    blocks = sorted(
        identity_df["block_number"].unique()
    )

    shuffled_blocks = np.array(
        blocks,
        dtype=int
    )

    rng.shuffle(shuffled_blocks)

    if len(shuffled_blocks) < 2:
        raise ValueError(
            f"Not enough blocks for identity: {identity}"
        )

    train_count = int(
        len(shuffled_blocks) * TRAIN_RATIO
    )

    train_count = max(
        1,
        min(train_count, len(shuffled_blocks) - 1)
    )

    train_blocks = set(
        shuffled_blocks[:train_count]
    )

    for block in blocks:

        split_name = (
            "train"
            if block in train_blocks
            else "evaluation"
        )

        block_records.append({
            "identity": identity,
            "block_number": int(block),
            "new_split": split_name,
        })


block_df = pd.DataFrame(block_records)


# ==================================================
# 6. MERGE NEW SPLIT ASSIGNMENTS
# ==================================================

# Remove the old chronological split column.
df = df.drop(
    columns=["split"],
    errors="ignore"
)

df = df.merge(
    block_df,
    on=["identity", "block_number"],
    how="left",
    validate="many_to_one",
)

df = df.rename(
    columns={"new_split": "split"}
)

if df["split"].isna().any():
    raise ValueError(
        "Some images do not have a split assignment."
    )


# ==================================================
# 7. REMOVE BOUNDARY-ADJACENT FRAMES
# ==================================================

df["keep"] = True

excluded_frame_records = []

for identity, group in df.groupby("identity"):

    block_splits = (
        group[
            ["block_number", "split"]
        ]
        .drop_duplicates()
        .sort_values("block_number")
    )

    blocks = block_splits[
        "block_number"
    ].to_numpy()

    splits = block_splits[
        "split"
    ].to_numpy()

    boundary_frames = set()

    for i in range(len(blocks) - 1):

        if splits[i] != splits[i + 1]:

            boundary = (
                (blocks[i] + 1) * BLOCK_SIZE
            )

            for frame in range(
                boundary - GAP_SIZE,
                boundary + GAP_SIZE
            ):
                boundary_frames.add(frame)

    if boundary_frames:

        mask = (
            (df["identity"] == identity)
            & df["frame_number"].isin(
                boundary_frames
            )
        )

        excluded_frame_records.extend(
            df.loc[
                mask,
                ["identity", "frame_number"]
            ].to_dict("records")
        )

        df.loc[mask, "keep"] = False


excluded_count = int((~df["keep"]).sum())

df = df[df["keep"]].copy()

print("\nBoundary-adjacent images excluded:", excluded_count)


# ==================================================
# 8. VERIFY DUPLICATE GROUP SEPARATION
# ==================================================

duplicate_check = (
    df.groupby("group_id")["split"]
    .nunique()
)

cross_split_groups = duplicate_check[
    duplicate_check > 1
]

if len(cross_split_groups) > 0:

    raise ValueError(
        "Duplicate group leakage detected. "
        "Some group IDs appear in both splits."
    )

print("Duplicate group separation: PASSED")


# ==================================================
# 9. VERIFY FRAME SEPARATION
# ==================================================

frame_check = (
    df.groupby(
        ["identity", "frame_number"]
    )["split"]
    .nunique()
)

if (frame_check > 1).any():

    raise ValueError(
        "The same frame appears in both splits."
    )

print("Same-frame separation: PASSED")


# ==================================================
# 10. SAVE NEW MANIFEST
# ==================================================

df = df.drop(
    columns=[
        "quality_key",
        "block_number",
        "block_id",
        "keep",
    ],
    errors="ignore"
)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nNew manifest saved:", OUTPUT_FILE)


# ==================================================
# 11. CREATE SUMMARY REPORT
# ==================================================

summary = (
    df.groupby(
        ["identity", "split"]
    )
    .size()
    .unstack(fill_value=0)
)

summary["total"] = summary.sum(axis=1)

summary.to_csv(SUMMARY_FILE)

print("\n========== BLOCKED SPLIT SUMMARY ==========")

print(summary.to_string())

train_total = int(
    (df["split"] == "train").sum()
)

evaluation_total = int(
    (df["split"] == "evaluation").sum()
)

print("\n========== FINAL COUNTS ==========")

print("Original manifest rows:", original_total)
print("High-quality images before exclusion:", 
      original_total - (
          original_total -
          len(pd.read_csv(INPUT_FILE).loc[
              pd.read_csv(INPUT_FILE)["quality"]
              .astype(str).str.lower().isin(
                  HIGH_QUALITY_LABELS
              )
          ])
      ))

print("Boundary exclusions:", excluded_count)
print("Retained images:", len(df))
print("Training images:", train_total)
print("Evaluation images:", evaluation_total)

print("\nTraining percentage:",
      round(train_total / len(df) * 100, 2), "%")

print("Evaluation percentage:",
      round(evaluation_total / len(df) * 100, 2), "%")

print("\nSummary saved:", SUMMARY_FILE)

print("\nOriginal manifest was not modified.")
print("Split generation completed successfully.")
