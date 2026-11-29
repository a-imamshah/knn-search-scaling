#!/usr/bin/env python3
"""CMP6138 term project: empirical scaling of exact vs approximate k-NN search
over multimodal (SigLIP) embeddings.

Each sweep varies exactly ONE parameter and keeps everything else fixed.
Results are appended row by row to a CSV so a crash never loses finished runs.

Examples
--------
  # smoke test on synthetic data (no FAISS needed)
  python run_sweeps.py --sweeps n k batch profile nprobe --methods brute_numpy ivf_numpy \
      --synthetic-n 60000 --repeats 3

  # real runs on the ABO SigLIP embeddings
  python run_sweeps.py --emb data/abo_siglip_b16.npy --sweeps all --out results/run_mt.csv
  python run_sweeps.py --emb data/abo_siglip_b16.npy --sweeps n batch profile --threads 1 \
      --out results/run_1t.csv
"""
import argparse
import os
import sys

# ---- thread count must be fixed BEFORE numpy / faiss are imported ---------------
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--emb", help="database embeddings (.npy/.npz/.parquet). Omit for synthetic data.")
p.add_argument("--query-emb", help="optional separate query embeddings, e.g. SigLIP text "
                                    "embeddings of product titles (text-to-image search)")
p.add_argument("--synthetic-n", type=int, default=60_000)
p.add_argument("--synthetic-d", type=int, default=768)
p.add_argument("--sweeps", nargs="+", default=["all"],
               choices=["all", "n", "d", "k", "batch", "nprobe", "efsearch", "profile", "block"])
p.add_argument("--methods", nargs="+", default=None,
               help="subset of: brute_numpy brute_numpy_sort ivf_numpy faiss_flat faiss_ivf "
                    "faiss_ivfpq faiss_hnsw (default: all that are importable)")
p.add_argument("--threads", type=int, default=None, help="BLAS/OpenMP threads (default: all)")
p.add_argument("--out", default="results/results.csv")
p.add_argument("--m", type=int, default=1000, help="number of queries per timed search (fixed)")
p.add_argument("--k", type=int, default=10, help="neighbours (fixed unless k-sweep)")
p.add_argument("--n-fixed", type=int, default=None,
               help="database size for sweeps that do not vary n (default: min(N, 100k))")
p.add_argument("--n-min", type=int, default=1024)
p.add_argument("--n-step", type=float, default=2.0, help="geometric step of the n grid")
p.add_argument("--warmup", type=int, default=2)
p.add_argument("--repeats", type=int, default=7)
p.add_argument("--build-repeats", type=int, default=3)
p.add_argument("--nprobe", type=int, default=8)
p.add_argument("--ivf-policy", choices=["sqrt", "fixed", "both"], default="both",
               help="nlist rule in the n-sweep: sqrt -> nlist=sqrt(nprobe*n) (derived optimum), "
                    "fixed -> nlist=--nlist-fixed")
p.add_argument("--nlist-fixed", type=int, default=1024)
p.add_argument("--niter", type=int, default=20, help="k-means iterations T")
p.add_argument("--train-mult", type=int, default=64, help="IVF training sample = train_mult*nlist")
p.add_argument("--hnsw-M", type=int, default=32)
p.add_argument("--hnsw-efc", type=int, default=200)
p.add_argument("--hnsw-efs", type=int, default=64)
p.add_argument("--pq-m", type=int, default=64)
p.add_argument("--topk-variants", nargs="+", default=["partition", "sort", "parallel"],
               help="top-k strategies compared in the profile sweep")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

if args.threads:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(args.threads)

import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from knnbench.data import load_dataset, pca_reduce  # noqa: E402
from knnbench.measure import (environment_info, peak_python_alloc, rss_bytes,  # noqa: E402
                              summarize, time_repeated)
from knnbench.methods import BruteNumpy, make_method, recall_at_k  # noqa: E402

try:
    import faiss  # noqa: E402

    HAVE_FAISS = True
    if args.threads:
        faiss.omp_set_num_threads(args.threads)
except ImportError:
    HAVE_FAISS = False

ALL_METHODS = ["brute_numpy", "brute_numpy_sort", "brute_numpy_parallel", "ivf_numpy", "faiss_flat", "faiss_ivf",
               "faiss_ivfpq", "faiss_hnsw"]
methods = args.methods or [m for m in ALL_METHODS if HAVE_FAISS or not m.startswith("faiss")]
if not HAVE_FAISS and any(m.startswith("faiss") for m in methods):
    sys.exit("FAISS methods requested but faiss is not installed (pip install faiss-cpu)")
sweeps = ["n", "d", "k", "batch", "nprobe", "efsearch", "profile", "block"] if "all" in args.sweeps \
    else args.sweeps
THREADS = args.threads or os.cpu_count()

# ------------------------------------------------------------------- output handling
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
FIELDS = ["sweep", "method", "variant", "threads", "n", "d", "k", "m", "param", "value",
          "t_median", "t_mean", "t_std", "t_min", "t_q25", "t_q75", "t_n",
          "per_query_median", "build_median", "build_std", "index_bytes", "peak_alloc_bytes",
          "rss_delta_build", "ndis_per_query", "recall", "imbalance", "t_matmul", "t_topk",
          "t_matmul_std", "t_topk_std"]
new_file = not os.path.exists(args.out)
fh = open(args.out, "a", newline="")
writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
if new_file:
    writer.writeheader()


def emit(row):
    row.setdefault("threads", THREADS)
    writer.writerow(row)
    fh.flush()
    short = {k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in row.items()
             if k in ("sweep", "method", "variant", "n", "d", "k", "m", "param", "value",
                      "per_query_median", "build_median", "recall", "ndis_per_query")}
    print(json.dumps(short), flush=True)


with open(os.path.splitext(args.out)[0] + "_env.json", "w") as f:
    json.dump({"args": vars(args), "env": environment_info(THREADS)}, f, indent=2, default=str)

# ------------------------------------------------------------------------- data
t0 = time.perf_counter()
X_all, Q_all = load_dataset(args.emb, n_queries=max(args.m, 4096), query_path=args.query_emb,
                            synthetic_n=args.synthetic_n, synthetic_d=args.synthetic_d,
                            seed=args.seed)
N, D_FULL = X_all.shape
N_FIXED = args.n_fixed or min(N, 100_000)
Q = Q_all[:args.m]
print(f"database {X_all.shape}, queries {Q_all.shape}, loaded in {time.perf_counter()-t0:.1f}s; "
      f"threads={THREADS}; faiss={HAVE_FAISS}; methods={methods}", flush=True)


def n_grid():
    g, n = [], args.n_min
    while n < N:
        g.append(int(n))
        n *= args.n_step
    g.append(N)
    return sorted(set(g))


def _exact(x, q, k):
    bf = BruteNumpy(block=256)
    bf.build(x)
    return bf.search(q, k)[1]


def ivf_params(n, policy, nprobe):
    if policy == "sqrt":
        nlist = int(round(math.sqrt(nprobe * n)))
    else:
        nlist = args.nlist_fixed
    nlist = max(nprobe, min(nlist, n // 39))   # >=39 training points per centroid (FAISS rule)
    return dict(nlist=nlist, nprobe=min(nprobe, nlist), niter=args.niter,
                train_size=args.train_mult * nlist, pq_m=args.pq_m)


def method_kwargs(name, n, policy="sqrt", nprobe=None):
    kw = dict(M=args.hnsw_M, efc=args.hnsw_efc, efs=args.hnsw_efs, block=1024)
    if "ivf" in name:
        kw.update(ivf_params(n, policy, nprobe or args.nprobe))
    return kw


def run_one(sweep, name, x, q, k, gt=None, variant="", param="", value="", kw=None,
            builder=None, measure_alloc=True):
    """Build (timed, build_repeats times) and search (warm-up + repeats); emit one row."""
    kw = kw or method_kwargs(name, len(x))
    build_times, rss_d = [], -1
    meth = builder
    if meth is None:
        for _ in range(max(1, args.build_repeats)):
            meth = make_method(name, **kw)
            r0 = rss_bytes()
            t = time.perf_counter()
            meth.build(x)
            build_times.append(time.perf_counter() - t)
            rss_d = rss_bytes() - r0
    times = time_repeated(lambda: meth.search(q, k), args.warmup, args.repeats)
    Dk, Ik = meth.search(q, k)
    row = dict(sweep=sweep, method=name, variant=variant, n=len(x), d=x.shape[1], k=k, m=len(q),
               param=param, value=value, **summarize(times))
    row["per_query_median"] = row["t_median"] / len(q)
    if build_times:
        row["build_median"] = float(np.median(build_times))
        row["build_std"] = float(np.std(build_times, ddof=1)) if len(build_times) > 1 else 0.0
    row["rss_delta_build"] = rss_d
    row["index_bytes"] = meth.index_bytes()
    if measure_alloc and not name.startswith("faiss"):
        row["peak_alloc_bytes"] = peak_python_alloc(lambda: meth.search(q, k))
    row["ndis_per_query"] = (meth.last_ndis / len(q)) if meth.last_ndis is not None else ""
    if gt is not None:
        row["recall"] = recall_at_k(Ik, gt[:, :k])
    if hasattr(meth, "imbalance_factor"):
        row["imbalance"] = meth.imbalance_factor()
    emit(row)
    return meth


# ------------------------------------------------------------------------- sweeps
def sweep_n():
    for n in n_grid():
        x = X_all[:n]
        gt = _exact(x, Q, args.k)
        for name in methods:
            if name in ("brute_numpy_sort", "brute_numpy_parallel"):
                continue  # covered by the k- and profile sweeps
            if "ivf" in name:
                pols = ["sqrt", "fixed"] if args.ivf_policy == "both" else [args.ivf_policy]
                for pol in pols:
                    kw = method_kwargs(name, n, pol)
                    if name == "ivf_numpy" and pol == "fixed":
                        continue  # keep runtime sane; FAISS shows the fixed policy
                    run_one("n", name, x, Q, args.k, gt, variant=f"{pol}(nlist={kw['nlist']})",
                            kw=kw)
            else:
                run_one("n", name, x, Q, args.k, gt)


def sweep_d():
    x0, q0 = X_all[:N_FIXED], Q
    for d in [32, 64, 128, 256, 512, D_FULL]:
        if d > D_FULL:
            continue
        x, q = pca_reduce(x0, q0, d, seed=args.seed)
        gt = _exact(x, q, args.k)
        for name in methods:
            if name in ("brute_numpy", "faiss_flat", "faiss_hnsw"):
                run_one("d", name, x, q, args.k, gt, param="d", value=d)


def sweep_k():
    x = X_all[:N_FIXED]
    for k in [1, 10, 100, 1000, 10000]:
        if k > len(x):
            continue
        for name in methods:
            if name in ("brute_numpy", "brute_numpy_sort", "brute_numpy_parallel", "faiss_flat"):
                run_one("k", name, x, Q, k, param="k", value=k)


def sweep_batch():
    x = X_all[:N_FIXED]
    for name in methods:
        if name not in ("brute_numpy", "faiss_flat", "faiss_hnsw", "faiss_ivf"):
            continue
        built = None
        for mq in [1, 4, 16, 64, 256, 1024, 4096]:
            q = Q_all[:mq]
            if built is None:
                built = run_one("batch", name, x, q, args.k, param="m", value=mq)
            else:
                run_one("batch", name, x, q, args.k, param="m", value=mq, builder=built)


def sweep_nprobe():
    x = X_all[:N_FIXED]
    gt = _exact(x, Q, args.k)
    for name in methods:
        if "ivf" not in name:
            continue
        kw = method_kwargs(name, len(x), "sqrt", nprobe=args.nprobe)
        built = None
        for npb in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
            if npb > kw["nlist"]:
                break
            if built is None:
                built = run_one("nprobe", name, x, Q, args.k, gt, param="nprobe", value=npb,
                                variant=f"nlist={kw['nlist']}", kw={**kw, "nprobe": npb})
            else:
                built.nprobe = npb
                run_one("nprobe", name, x, Q, args.k, gt, param="nprobe", value=npb,
                        variant=f"nlist={kw['nlist']}", builder=built)


def sweep_efsearch():
    if "faiss_hnsw" not in methods:
        return
    x = X_all[:N_FIXED]
    gt = _exact(x, Q, args.k)
    built = None
    for efs in [10, 16, 32, 64, 128, 256, 512]:
        if built is None:
            kw = method_kwargs("faiss_hnsw", len(x))
            kw["efs"] = efs
            built = run_one("efsearch", "faiss_hnsw", x, Q, args.k, gt, param="efSearch",
                            value=efs, kw=kw)
        else:
            built.efs = efs
            run_one("efsearch", "faiss_hnsw", x, Q, args.k, gt, param="efSearch", value=efs,
                    builder=built)


def sweep_profile():
    """Bottleneck: split brute-force time into GEMM vs top-k selection, for both top-k
    strategies, across n."""
    for n in n_grid():
        x = X_all[:n]
        for topk in args.topk_variants:
            bf = BruteNumpy(topk=topk)
            bf.build(x)
            mm, tk = [], []

            def once():
                bf.search(Q, args.k)
                mm.append(bf.timings["matmul"])
                tk.append(bf.timings["topk"])

            times = time_repeated(once, args.warmup, args.repeats)
            mm, tk = mm[args.warmup:], tk[args.warmup:]
            row = dict(sweep="profile", method=bf.name, n=n, d=x.shape[1], k=args.k, m=len(Q),
                       **summarize(times), t_matmul=float(np.median(mm)),
                       t_topk=float(np.median(tk)), t_matmul_std=float(np.std(mm, ddof=1)),
                       t_topk_std=float(np.std(tk, ddof=1)))
            row["per_query_median"] = row["t_median"] / len(Q)
            emit(row)


def sweep_block():
    """Improvement experiment: query-block size b of the brute-force GEMM. The score
    buffer is b*n*4 bytes; small b keeps it in cache but makes the GEMM thinner.
    Full database, 4096 queries, only b varies."""
    x = X_all
    q = Q_all[:4096]
    for b in [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]:
        bf = BruteNumpy(topk="partition", block=b)
        bf.build(x)
        mm, tk = [], []

        def once():
            bf.search(q, args.k)
            mm.append(bf.timings["matmul"])
            tk.append(bf.timings["topk"])

        times = time_repeated(once, args.warmup, args.repeats)
        mm, tk = mm[args.warmup:], tk[args.warmup:]
        row = dict(sweep="block", method="brute_numpy", n=len(x), d=x.shape[1], k=args.k,
                   m=len(q), param="block", value=b, **summarize(times),
                   t_matmul=float(np.median(mm)), t_topk=float(np.median(tk)),
                   t_matmul_std=float(np.std(mm, ddof=1)), t_topk_std=float(np.std(tk, ddof=1)),
                   index_bytes=bf.index_bytes())
        row["per_query_median"] = row["t_median"] / len(q)
        row["peak_alloc_bytes"] = peak_python_alloc(lambda: bf.search(q, args.k))
        emit(row)


for s in sweeps:
    print(f"\n=== sweep: {s} ===", flush=True)
    t = time.perf_counter()
    {"n": sweep_n, "d": sweep_d, "k": sweep_k, "batch": sweep_batch, "nprobe": sweep_nprobe,
     "efsearch": sweep_efsearch, "profile": sweep_profile, "block": sweep_block}[s]()
    print(f"=== {s} done in {time.perf_counter()-t:.1f}s ===", flush=True)
fh.close()
