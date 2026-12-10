"""Overview-only document embeddings for clustering.

The retrieval pipeline's "plot" embeddings include the genre names in the
embedded text. Clustering them and comparing the clusters with genres would be
circular, so clustering uses embeddings of the English overview alone.
Vectors are cached under mining/data/cache/ and reused when the IDs match.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from movie_data import MINING_DIR

MODEL_NAME = "intfloat/multilingual-e5-base"  # same model as the retrieval scripts
CACHE_DIR = MINING_DIR / "data" / "cache"


def overview_embeddings(df: pd.DataFrame, batch_size: int = 32) -> np.ndarray:
    """Return L2-normalized e5 vectors of overview_en, row-aligned with df."""
    vector_path = CACHE_DIR / "e5_overview.npy"
    ids_path = CACHE_DIR / "e5_overview_ids.json"
    doc_ids = df["doc_id"].tolist()

    if vector_path.is_file() and ids_path.is_file():
        cached_ids = json.loads(ids_path.read_text(encoding="utf-8"))
        if cached_ids == doc_ids:
            return np.load(vector_path)
        if set(doc_ids) <= set(cached_ids):
            position = {doc_id: i for i, doc_id in enumerate(cached_ids)}
            return np.load(vector_path)[[position[d] for d in doc_ids]]

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME)
    model.max_seq_length = 512
    texts = ["passage: " + text for text in df["overview_en"]]
    print(f"Encoding {len(texts):,} overviews with {MODEL_NAME} (one-time, cached) ...")
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(vector_path, vectors)
    ids_path.write_text(json.dumps(doc_ids), encoding="utf-8")
    return vectors
