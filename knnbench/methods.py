"""k-NN search methods under maximum inner product (= cosine on L2-normalised vectors).

Every method exposes:
    build(X)              -> None        (index construction; timed separately)
    search(Q, k)          -> (D, I)      scores and ids, shape (m, k), best first
    index_bytes()         -> int         memory held by the index / database copy
    last_ndis             -> int | None  distance computations in the last search()
                                         (hardware-independent operation count)
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- utils
def topk_partition(s: np.ndarray, k: int):
    """Row-wise top-k via introselect (np.argpartition): expected Theta(n) per row,
    then sort only the k winners: Theta(k log k)."""
    n = s.shape[1]
    k = min(k, n)
    if k == n:
        idx = np.argsort(-s, axis=1)
        return np.take_along_axis(s, idx, 1), idx
    part = np.argpartition(-s, k - 1, axis=1)[:, :k]
    vals = np.take_along_axis(s, part, 1)
    order = np.argsort(-vals, axis=1)
    return np.take_along_axis(vals, order, 1), np.take_along_axis(part, order, 1)


_POOL = None


def topk_parallel(s: np.ndarray, k: int, threads: int | None = None):
    """Improved top-k: (i) no negated copy of S (select the k largest directly with
    kth = n-k), (ii) rows split over P threads. NumPy releases the GIL inside
    argpartition, so the Theta(m n) selection work is spread over P cores:
    span Theta(m n / P) instead of Theta(m n)."""
    global _POOL
    import os
    from concurrent.futures import ThreadPoolExecutor

    m, n = s.shape
    k = min(k, n)
    P = threads or int(os.environ.get("OMP_NUM_THREADS", 0)) or os.cpu_count() or 1
    if _POOL is None or _POOL._max_workers != P:
        _POOL = ThreadPoolExecutor(P)
    I = np.empty((m, k), np.int64)
    D = np.empty((m, k), s.dtype)

    def work(rows):
        a, b = rows
        blk = s[a:b]
        part = np.argpartition(blk, n - k, axis=1)[:, n - k:] if k < n else \
            np.broadcast_to(np.arange(n), (b - a, n)).copy()
        vals = np.take_along_axis(blk, part, 1)
        order = np.argsort(-vals, axis=1)
        I[a:b] = np.take_along_axis(part, order, 1)
        D[a:b] = np.take_along_axis(vals, order, 1)

    edges = np.linspace(0, m, min(P, m) + 1).astype(int)
    list(_POOL.map(work, zip(edges[:-1], edges[1:])))
    return D, I


def topk_fullsort(s: np.ndarray, k: int):
    """Row-wise top-k via full sort: Theta(n log n) per row (baseline for the k-sweep)."""
    idx = np.argsort(-s, axis=1)[:, :k]
    return np.take_along_axis(s, idx, 1), idx


# --------------------------------------------------------------- NumPy brute force
class BruteNumpy:
    """Exact search: S = Q X^T (one BLAS GEMM per query block) + row-wise top-k.
    Queries are processed in blocks of `block` rows so the score buffer is
    O(block * n) instead of O(m * n)."""

    def __init__(self, topk: str = "partition", block: int = 1024):
        self.topk = {"partition": topk_partition, "sort": topk_fullsort,
                     "parallel": topk_parallel}[topk]
        self.block = block
        self.name = f"brute_numpy_{topk}"
        self.last_ndis = None
        self.timings = {}

    def build(self, x: np.ndarray):
        self.x = x  # no preprocessing: Theta(1) build (we only keep a reference)

    def search(self, q: np.ndarray, k: int, profile: bool = False):
        import time

        m = len(q)
        D = np.empty((m, min(k, len(self.x))), np.float32)
        I = np.empty((m, min(k, len(self.x))), np.int64)
        t_mm = t_sel = 0.0
        for s in range(0, m, self.block):
            qb = q[s:s + self.block]
            t0 = time.perf_counter()
            scores = qb @ self.x.T
            t1 = time.perf_counter()
            D[s:s + len(qb)], I[s:s + len(qb)] = self.topk(scores, k)
            t2 = time.perf_counter()
            t_mm += t1 - t0
            t_sel += t2 - t1
        self.timings = {"matmul": t_mm, "topk": t_sel}
        self.last_ndis = m * len(self.x)
        return D, I

    def index_bytes(self):
        return self.x.nbytes


# ---------------------------------------------------------------- NumPy IVF (ours)
class IVFNumpy:
    """Transparent reference implementation of an inverted-file index.

    Build: spherical k-means (Lloyd, T iterations) on a training sample, then assign
    every vector to its nearest centroid and store lists contiguously.
    Query: score nlist centroids, keep the nprobe best, exhaustively scan those lists.
    Kept simple on purpose so the code maps 1:1 to the complexity derivation;
    FAISS IVF is the optimised counterpart."""

    def __init__(self, nlist: int, nprobe: int, niter: int = 20, train_size: int | None = None,
                 seed: int = 0):
        self.nlist, self.nprobe, self.niter = nlist, nprobe, niter
        self.train_size = train_size
        self.seed = seed
        self.name = f"ivf_numpy"
        self.last_ndis = None

    def _kmeans(self, x):
        rng = np.random.default_rng(self.seed)
        c = x[rng.choice(len(x), self.nlist, replace=False)].copy()
        for _ in range(self.niter):
            a = np.argmax(x @ c.T, axis=1)                         # Theta(n_t * nlist * d)
            sums = np.zeros_like(c)
            np.add.at(sums, a, x)                                   # Theta(n_t * d)
            counts = np.bincount(a, minlength=self.nlist)
            empty = counts == 0
            c[~empty] = sums[~empty] / counts[~empty, None]
            c[empty] = x[rng.choice(len(x), empty.sum(), replace=False)]
            c /= np.linalg.norm(c, axis=1, keepdims=True)
        return c

    def build(self, x):
        nt = len(x) if self.train_size is None else min(len(x), self.train_size)
        rng = np.random.default_rng(self.seed)
        train = x if nt == len(x) else x[rng.choice(len(x), nt, replace=False)]
        self.c = self._kmeans(train)
        assign = np.empty(len(x), np.int64)
        for s in range(0, len(x), 65536):                           # Theta(n * nlist * d)
            assign[s:s + 65536] = np.argmax(x[s:s + 65536] @ self.c.T, axis=1)
        order = np.argsort(assign, kind="stable")
        self.ids = order
        self.xs = np.ascontiguousarray(x[order])
        counts = np.bincount(assign, minlength=self.nlist)
        self.offsets = np.concatenate([[0], np.cumsum(counts)])
        self.list_sizes = counts

    def imbalance_factor(self):
        n = self.list_sizes.sum()
        return float(self.nlist * np.sum(self.list_sizes.astype(np.float64) ** 2) / n ** 2)

    def search(self, q, k):
        cs = q @ self.c.T                                           # Theta(m * nlist * d)
        probes = np.argpartition(-cs, self.nprobe - 1, axis=1)[:, :self.nprobe]
        D = np.full((len(q), k), -np.inf, np.float32)
        I = np.full((len(q), k), -1, np.int64)
        ndis = 0
        for i in range(len(q)):
            sl = [np.arange(self.offsets[p], self.offsets[p + 1]) for p in probes[i]]
            rows = np.concatenate(sl)
            ndis += len(rows)
            if len(rows) == 0:
                continue
            s = self.xs[rows] @ q[i]                                # Theta(|candidates| * d)
            kk = min(k, len(rows))
            d_, i_ = topk_partition(s[None, :], kk)
            D[i, :kk], I[i, :kk] = d_[0], self.ids[rows[i_[0]]]
        self.last_ndis = ndis + len(q) * self.nlist
        return D, I

    def index_bytes(self):
        return self.xs.nbytes + self.c.nbytes + self.ids.nbytes + self.offsets.nbytes


# --------------------------------------------------------------------------- FAISS
def _faiss():
    import faiss  # pip install faiss-cpu

    return faiss


class FaissBase:
    last_ndis = None

    def index_bytes(self):
        faiss = _faiss()
        return int(faiss.serialize_index(self.index).nbytes)


class FaissFlat(FaissBase):
    """Exact search with FAISS (BLAS GEMM for large batches + heap-based top-k: n log k)."""

    name = "faiss_flat"

    def build(self, x):
        faiss = _faiss()
        self.index = faiss.IndexFlatIP(x.shape[1])
        self.index.add(x)
        self.n = len(x)

    def search(self, q, k):
        D, I = self.index.search(q, k)
        self.last_ndis = len(q) * self.n
        return D, I


class FaissIVF(FaissBase):
    def __init__(self, nlist: int, nprobe: int, niter: int = 20, train_size: int | None = None,
                 pq_m: int | None = None):
        self.nlist, self.nprobe, self.niter = nlist, nprobe, niter
        self.train_size, self.pq_m = train_size, pq_m
        self.name = "faiss_ivfpq" if pq_m else "faiss_ivf"

    def build(self, x):
        faiss = _faiss()
        d = x.shape[1]
        quant = faiss.IndexFlatIP(d)
        if self.pq_m:
            self.index = faiss.IndexIVFPQ(quant, d, self.nlist, self.pq_m, 8,
                                          faiss.METRIC_INNER_PRODUCT)
        else:
            self.index = faiss.IndexIVFFlat(quant, d, self.nlist, faiss.METRIC_INNER_PRODUCT)
        self.index.cp.niter = self.niter
        self.index.cp.max_points_per_centroid = 10**9  # use exactly the sample we pass
        nt = len(x) if self.train_size is None else min(len(x), self.train_size)
        rng = np.random.default_rng(0)
        train = x if nt == len(x) else x[rng.choice(len(x), nt, replace=False)]
        self.index.train(train)
        self.index.add(x)
        self.index.nprobe = self.nprobe
        self._quant = quant  # keep python reference alive

    def imbalance_factor(self):
        return float(self.index.invlists.imbalance_factor())

    def search(self, q, k):
        faiss = _faiss()
        self.index.nprobe = self.nprobe
        faiss.cvar.indexIVF_stats.reset()
        D, I = self.index.search(q, k)
        st = faiss.cvar.indexIVF_stats
        self.last_ndis = int(st.ndis) + len(q) * self.nlist  # list scans + coarse quantizer
        return D, I


class FaissHNSW(FaissBase):
    def __init__(self, M: int = 32, ef_construction: int = 200, ef_search: int = 64):
        self.M, self.efc, self.efs = M, ef_construction, ef_search
        self.name = "faiss_hnsw"

    def build(self, x):
        faiss = _faiss()
        self.index = faiss.IndexHNSWFlat(x.shape[1], self.M, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = self.efc
        self.index.add(x)

    def search(self, q, k):
        faiss = _faiss()
        self.index.hnsw.efSearch = max(self.efs, k)
        faiss.cvar.hnsw_stats.reset()
        D, I = self.index.search(q, k)
        self.last_ndis = int(faiss.cvar.hnsw_stats.ndis)
        return D, I


def make_method(name: str, **kw):
    if name == "brute_numpy":
        return BruteNumpy(topk="partition", **{k: v for k, v in kw.items() if k == "block"})
    if name == "brute_numpy_parallel":
        return BruteNumpy(topk="parallel", **{k: v for k, v in kw.items() if k == "block"})
    if name == "brute_numpy_sort":
        return BruteNumpy(topk="sort", **{k: v for k, v in kw.items() if k == "block"})
    if name == "ivf_numpy":
        return IVFNumpy(kw["nlist"], kw["nprobe"], kw.get("niter", 20), kw.get("train_size"))
    if name == "faiss_flat":
        return FaissFlat()
    if name == "faiss_ivf":
        return FaissIVF(kw["nlist"], kw["nprobe"], kw.get("niter", 20), kw.get("train_size"))
    if name == "faiss_ivfpq":
        return FaissIVF(kw["nlist"], kw["nprobe"], kw.get("niter", 20), kw.get("train_size"),
                        pq_m=kw.get("pq_m", 64))
    if name == "faiss_hnsw":
        return FaissHNSW(kw.get("M", 32), kw.get("efc", 200), kw.get("efs", 64))
    raise ValueError(name)


def recall_at_k(I_approx: np.ndarray, I_exact: np.ndarray) -> float:
    k = I_exact.shape[1]
    hits = sum(len(np.intersect1d(a[:k], b)) for a, b in zip(I_approx, I_exact))
    return hits / (len(I_exact) * k)
