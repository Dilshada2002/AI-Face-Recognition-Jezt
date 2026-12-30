
import numpy as np
import pandas as pd

from pathlib import Path

OUTPUT_DIR = Path("results/arcface_embeddings_blocked")

embeddings = np.load(
    OUTPUT_DIR / "full_embeddings.npy"
)

metadata = pd.read_csv(
    OUTPUT_DIR / "full_metadata.csv"
)

print("========== EMBEDDING VALIDATION ==========")

print("Embedding shape:", embeddings.shape)
print("Metadata rows:", len(metadata))

print("\nFinite values:",
      np.isfinite(embeddings).all())

norms = np.linalg.norm(embeddings, axis=1)

print("Minimum embedding norm:", norms.min())
print("Maximum embedding norm:", norms.max())

print("\nEmbedding index validation:")

successful = metadata[
    metadata["status"] == "Success"
]

indices = successful["embedding_index"].to_numpy()

print("Successful metadata rows:", len(successful))
print("Unique embedding indices:", len(np.unique(indices)))
print("Minimum index:", indices.min())
print("Maximum index:", indices.max())

assert len(embeddings) == len(successful)
assert len(np.unique(indices)) == len(embeddings)
assert np.array_equal(
    np.sort(indices),
    np.arange(len(embeddings))
)
assert np.isfinite(embeddings).all()
assert np.allclose(norms, 1.0, atol=1e-4)

print("\nAll validation checks passed!")

print("\nIdentity and split summary:")

print(
    successful.groupby(
        ["identity", "split"]
    ).size().unstack(fill_value=0)
)
