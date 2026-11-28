"""Loading embeddings, building query sets, dimensionality reduction."""
from __future__ import annotations

import numpy as np


def _load_array(path: str) -> np.ndarray:
    if path.endswith(".npy"):
        arr = np.load(path, mmap_mode="r")
    elif path.endswith(".npz"):
        z = np.load(path)
        key = "embeddings" if "embeddings" in z.files else z.files[0]
        arr = z[key]
    elif path.endswith(".parquet"):
        import pandas as pd

        df = pd.read_parquet(path)
        col = "embedding" if "embedding" in df.columns else df.columns[-1]
        arr = np.stack(df[col].to_numpy())
    else:
        raise ValueError(f"Unsupported embedding file: {path} (use .npy/.npz/.parquet)")
    return np.ascontiguousarray(arr, dtype=np.float32)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (x / norms).astype(np.float32, copy=False)


def synthetic_embeddings(n: int, d: int = 768, n_clusters: int = 200, seed: int = 0) -> np.ndarray:
    """Clustered, L2-normalised vectors that roughly mimic image embeddings.
    Used only for smoke tests; real experiments use the SigLIP ABO embeddings."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, d)).astype(np.float32)
    labels = rng.integers(0, n_clusters, size=n)
    x = centers[labels] + 0.6 * rng.standard_normal((n, d)).astype(np.float32)
    return l2_normalize(x)


def load_dataset(emb_path: str | None, n_queries: int, query_path: str | None = None,
                 synthetic_n: int = 50_000, synthetic_d: int = 768, seed: int = 0):
    """Return (database X, queries Q). Both L2-normalised float32.

    If no separate query file is given, `n_queries` random rows are held out of the
    database (so a query is never its own nearest neighbour)."""
    rng = np.random.default_rng(seed)
    if emb_path is None:
        all_x = synthetic_embeddings(synthetic_n + n_queries, synthetic_d, seed=seed)
    else:
        all_x = l2_normalize(_load_array(emb_path))

    if query_path is not None:
        q = l2_normalize(_load_array(query_path))
        if len(q) > n_queries:
            q = q[rng.choice(len(q), n_queries, replace=False)]
        x = all_x
    else:
        perm = rng.permutation(len(all_x))
        q, x = all_x[perm[:n_queries]], all_x[perm[n_queries:]]
    # Shuffle database once so that every prefix X[:n] is a uniform random subsample.
    x = x[rng.permutation(len(x))]
    return np.ascontiguousarray(x), np.ascontiguousarray(q)


def pca_reduce(x: np.ndarray, q: np.ndarray, d: int, fit_n: int = 50_000, seed: int = 0):
    """Project database and queries onto the top-d principal components (fit on a sample),
    then re-normalise. Changes only d; n and the query set stay fixed."""
    if d >= x.shape[1]:
        return x, q
    rng = np.random.default_rng(seed)
    sample = x[rng.choice(len(x), min(fit_n, len(x)), replace=False)]
    mu = sample.mean(axis=0)
    _, _, vt = np.linalg.svd(sample - mu, full_matrices=False)
    p = vt[:d].T.astype(np.float32)
    return l2_normalize((x - mu) @ p), l2_normalize((q - mu) @ p)
