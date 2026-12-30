
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from insightface.app import FaceAnalysis


# --------------------------------
# 1. Configuration
# --------------------------------

MANIFEST = Path(
    "results/dataset_split_manifest_blocked.csv"
)

MODEL_PATH = Path("models/face_landmarker.task")

OUTPUT_DIR = Path(
    "results/arcface_embeddings_blocked"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TEMPLATE = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.2041],
    [70.7299, 92.2041]
], dtype=np.float32)


# --------------------------------
# 2. Load ArcFace
# --------------------------------

print("Loading pretrained ArcFace...")

app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

app.prepare(
    ctx_id=-1,
    det_size=(640, 640)
)

recognition_model = app.models["recognition"]


# --------------------------------
# 3. Load MediaPipe FaceLandmarker
# --------------------------------

print("Loading MediaPipe FaceLandmarker...")

base_options = python.BaseOptions(
    model_asset_path=str(MODEL_PATH)
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    num_faces=5
)

landmarker = vision.FaceLandmarker.create_from_options(
    options
)


# --------------------------------
# 4. Get five facial landmarks
# --------------------------------

def get_five_points(landmarks, width, height):

    def point(index):
        return np.array([
            landmarks[index].x * width,
            landmarks[index].y * height
        ], dtype=np.float32)

    left_eye = (point(33) + point(133)) / 2
    right_eye = (point(362) + point(263)) / 2
    nose = point(1)
    left_mouth = point(61)
    right_mouth = point(291)

    return np.array([
        left_eye,
        right_eye,
        nose,
        left_mouth,
        right_mouth
    ], dtype=np.float32)


# --------------------------------
# 5. Extract one face embedding
# --------------------------------

def extract_embedding(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        return None, "Unreadable image"

    height, width = image.shape[:2]

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = landmarker.detect(mp_image)

    if not result.face_landmarks:
        return None, "Detection failure"

    selected = max(
        result.face_landmarks,
        key=lambda face: (
            max(p.x for p in face) - min(p.x for p in face)
        ) * (
            max(p.y for p in face) - min(p.y for p in face)
        )
    )

    source_points = get_five_points(
        selected,
        width,
        height
    )

    matrix, _ = cv2.estimateAffinePartial2D(
        source_points,
        TEMPLATE,
        method=cv2.LMEDS
    )

    if matrix is None:
        return None, "Alignment failure"

    aligned = cv2.warpAffine(
        image,
        matrix,
        (112, 112),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT
    )

    embedding = recognition_model.get_feat(
        aligned
    ).flatten()

    norm = np.linalg.norm(embedding)

    if norm == 0 or not np.isfinite(norm):
        return None, "Invalid embedding"

    embedding = embedding / norm

    return embedding.astype(np.float32), "Success"


# --------------------------------
# 6. Load blocked dataset manifest
# --------------------------------

print("Reading blocked dataset manifest...")

df = pd.read_csv(MANIFEST)

required_columns = {
    "path",
    "identity",
    "quality",
    "split"
}

missing = required_columns - set(df.columns)

if missing:
    raise ValueError(
        f"Missing manifest columns: {sorted(missing)}"
    )

df["quality"] = (
    df["quality"].astype(str).str.strip().str.lower()
)

df["split"] = (
    df["split"].astype(str).str.strip().str.lower()
)

df = df[
    (df["quality"] == "high_quality") &
    (df["split"].isin(["train", "evaluation"]))
].copy()

df = df.sort_values(
    ["identity", "split", "path"]
).reset_index(drop=True)

print("Total images selected:", len(df))
print(
    "Training images:",
    (df["split"] == "train").sum()
)
print(
    "Evaluation images:",
    (df["split"] == "evaluation").sum()
)


# --------------------------------
# 7. Extract all embeddings
# --------------------------------

embeddings = []
records = []

total = len(df)

for index, sample in df.iterrows():

    path = Path(sample["path"])

    embedding, status = extract_embedding(path)

    embedding_index = -1

    if embedding is not None:
        embedding_index = len(embeddings)
        embeddings.append(embedding)

    records.append({
        "path": str(path),
        "identity": sample["identity"],
        "split": sample["split"],
        "status": status,
        "embedding_index": embedding_index
    })

    current = index + 1

    if current % 100 == 0 or current == total:

        successful = len(embeddings)

        print(
            f"{current}/{total} processed | "
            f"Successful: {successful} | "
            f"Failed: {current - successful}"
        )


# --------------------------------
# 8. Save embeddings and metadata
# --------------------------------

embedding_array = np.array(
    embeddings,
    dtype=np.float32
)

metadata = pd.DataFrame(records)

np.save(
    OUTPUT_DIR / "full_embeddings.npy",
    embedding_array
)

metadata.to_csv(
    OUTPUT_DIR / "full_metadata.csv",
    index=False
)

landmarker.close()


# --------------------------------
# 9. Final summary
# --------------------------------

print("\nBLOCKED SPLIT EXTRACTION COMPLETED")

print("Total images:", total)
print("Successful embeddings:", len(embeddings))
print("Failed extractions:", total - len(embeddings))
print("Embedding shape:", embedding_array.shape)

print("\nStatus summary:")
print(metadata["status"].value_counts())

print("\nSplit and status summary:")
print(
    metadata.groupby(["split", "status"]).size()
)

print("\nSaved files:")
print(OUTPUT_DIR / "full_embeddings.npy")
print(OUTPUT_DIR / "full_metadata.csv")
