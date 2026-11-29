#!/usr/bin/env python3
"""Turn sweep CSVs into log-log plots, fitted growth exponents and break-even points.

  python analyze.py results/run_mt.csv results/run_1t.csv --outdir results/figs

Outputs (in --outdir): one PDF+PNG per figure, slopes.csv / slopes.md (empirical
exponents with 95% CIs), breakeven.csv (queries needed before an index pays off).
"""
import argparse
import math
import os

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("csv", nargs="+")
p.add_argument("--outdir", default="results/figs")
p.add_argument("--nprobe", type=int, default=8, help="nprobe used in the n-sweep (reference line)")
p.add_argument("--fit-min-n", type=int, default=16384,
               help="fit n-sweep slopes only for n >= this (asymptotic regime); "
                    "a full-range fit is reported too")
args = p.parse_args()
os.makedirs(args.outdir, exist_ok=True)

df = pd.concat([pd.read_csv(f).assign(_src=i) for i, f in enumerate(args.csv)], ignore_index=True)
df["variant"] = df["variant"].fillna("").astype(str)
# if the same configuration was measured in several runs, keep the most recent file's row
_KEY = ["sweep", "method", "variant", "threads", "n", "d", "k", "m", "value"]
df = df.sort_values("_src").drop_duplicates(_KEY, keep="last").drop(columns="_src")
multi_threads = df["threads"].nunique() > 1

plt.rcParams.update({"figure.figsize": (3.5, 2.6), "font.size": 8, "axes.grid": True,
                     "grid.alpha": 0.3, "legend.fontsize": 6.5, "lines.markersize": 3.5,
                     "savefig.bbox": "tight"})  # IEEE single-column width = 3.5 in


def label(r):
    s = r["method"]
    if r["variant"]:
        s += f" [{r['variant'].split('(')[0]}]"
    if multi_threads:
        s += f" ({int(r['threads'])}t)"
    return s


df["label"] = df.apply(label, axis=1)

# one fixed colour per method family across every figure
_FAMILY = ["brute_numpy", "faiss_flat", "ivf_numpy", "faiss_ivf", "faiss_ivfpq", "faiss_hnsw",
           "brute_numpy_sort", "brute_numpy_partition", "brute_numpy_parallel"]
_CMAP = plt.get_cmap("tab10").colors


def color_for(lab):
    base = lab.split(" ")[0].split(":")[0]
    i = _FAMILY.index(base) if base in _FAMILY else len(_FAMILY)
    return _CMAP[i % 10]


def style_for(lab):
    return "--" if "[fixed" in lab or ":topk" in lab else "-"


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.outdir, f"{name}.{ext}"), dpi=200)
    plt.close(fig)


def fit_loglog(x, y):
    """OLS of log y = a + b log x. Returns slope b, 95% CI half-width, R^2."""
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return math.nan, math.nan, math.nan
    A = np.vstack([np.ones_like(x), x]).T
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    yhat = A @ coef
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    dof = len(x) - 2
    se = math.sqrt(ss_res / dof / np.sum((x - x.mean()) ** 2)) if dof > 0 else math.nan
    try:
        from scipy.stats import t as tdist

        tq = tdist.ppf(0.975, dof)
    except Exception:
        tq = 1.96
    return coef[1], tq * se, 1 - ss_res / ss_tot if ss_tot > 0 else math.nan


slopes = []


def add_slope(sweep, lab, xname, yname, x, y, rng=""):
    b, ci, r2 = fit_loglog(x, y)
    if not math.isnan(b):
        slopes.append(dict(sweep=sweep, series=lab, x=xname, y=yname, range=rng,
                           slope=round(b, 3), ci95=round(ci, 3), r2=round(r2, 4),
                           points=len(x)))


def loglog_plot(sub, xcol, ycol, name, xlabel, ylabel, sweep, err=True, scale_y=1.0,
                fit=True, ref=None):
    if sub.empty:
        return
    fig, ax = plt.subplots()
    for lab, g in sub.groupby("label"):
        g = g.sort_values(xcol)
        y = g[ycol].astype(float) * scale_y
        if err and "t_q25" in g and ycol in ("per_query_median", "t_median"):
            div = g["m"] if ycol == "per_query_median" else 1
            lo = y - g["t_q25"] / div * scale_y
            hi = g["t_q75"] / div * scale_y - y
            ax.errorbar(g[xcol], y, yerr=[lo.clip(lower=0), hi.clip(lower=0)], marker="o",
                        capsize=1.5, label=lab, color=color_for(lab), ls=style_for(lab))
        else:
            ax.plot(g[xcol], y, marker="o", label=lab, color=color_for(lab), ls=style_for(lab))
        if fit:
            add_slope(sweep, lab, xcol, ycol, g[xcol], y, "all")
            if sweep == "n":
                gg = g[g[xcol] >= args.fit_min_n]
                add_slope(sweep, lab, xcol, ycol, gg[xcol], gg[ycol].astype(float),
                          f"n>={args.fit_min_n}")
    if ref:
        for (xs, ys, lab) in ref:
            ax.plot(xs, ys, "k--", lw=0.8, alpha=0.6, label=lab)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    save(fig, name)


# ----------------------------------------------------------------------- n-sweep
n = df[df.sweep == "n"]
loglog_plot(n, "n", "per_query_median", "fig_n_query", "database size $n$",
            "latency per query [ms]", "n", scale_y=1e3)
if n["ndis_per_query"].notna().any():
    nn = n[n.ndis_per_query.notna()]
    xs = np.array(sorted(nn.n.unique()), float)
    ref = [(xs, xs, "theory: $n$")]
    if nn.method.str.contains("ivf").any():
        ref.append((xs, 2 * np.sqrt(args.nprobe * xs),
                    r"theory: $2\sqrt{n_{probe}\,n}$"))
    loglog_plot(nn, "n", "ndis_per_query", "fig_n_ndis", "database size $n$",
                "distance computations / query", "n", err=False, ref=ref)
b = n[n.build_median.notna() & (n.build_median > 0)]
b = b[~b.method.str.startswith("brute")]
b2 = b.copy()
b2["per_query_median"] = b2["build_median"]
loglog_plot(b2, "n", "build_median", "fig_n_build", "database size $n$", "build time [s]", "n_build",
            err=False)
loglog_plot(n, "n", "index_bytes", "fig_n_memory", "database size $n$", "index size [MB]",
            "n_mem", err=False, scale_y=1e-6)

# ------------------------------------------------------------------- d, k, batch
d = df[df.sweep == "d"].copy()
d["dval"] = d["d"]
loglog_plot(d, "dval", "per_query_median", "fig_d_query", "embedding dimension $d$",
            "latency per query [ms]", "d", scale_y=1e3)
k = df[df.sweep == "k"].copy()
loglog_plot(k, "k", "per_query_median", "fig_k_query", "neighbours $k$",
            "latency per query [ms]", "k", scale_y=1e3)
bt = df[df.sweep == "batch"].copy()
bt["mval"] = bt["m"]
loglog_plot(bt, "mval", "per_query_median", "fig_batch_query", "query batch size $m$",
            "latency per query [ms]", "batch", scale_y=1e3)
loglog_plot(bt, "mval", "t_median", "fig_batch_total", "query batch size $m$",
            "time per batch [s]", "batch_total")

# ------------------------------------------------------ cost-quality trade-off
tr = df[df.sweep.isin(["nprobe", "efsearch"])]
if not tr.empty:
    fig, ax = plt.subplots()
    for lab, g in tr.groupby("label"):
        g = g.sort_values("value", key=lambda s: s.astype(float))
        ax.plot(g["per_query_median"] * 1e3, g["recall"], marker="o", label=lab,
                color=color_for(lab))
        for _, r in g.iterrows():
            ax.annotate(str(int(float(r["value"]))), (r["per_query_median"] * 1e3, r["recall"]),
                        fontsize=5, xytext=(2, -5), textcoords="offset points")
    exact = df[(df.sweep == "n") & df.method.isin(["faiss_flat", "brute_numpy"])]
    if not exact.empty and not tr.empty:
        nf = tr.n.iloc[0]
        for lab, g in exact[exact.n == nf].groupby("label"):
            ax.axvline(g.per_query_median.iloc[0] * 1e3, ls=":", lw=0.8, color="gray")
            ax.annotate(f"exact {g.method.iloc[0]}", (g.per_query_median.iloc[0] * 1e3, 0.5),
                        rotation=90, fontsize=5)
    ax.set_xscale("log")
    ax.set_xlabel("latency per query [ms]")
    ax.set_ylabel(f"recall@{int(tr.k.iloc[0])}")
    ax.legend()
    save(fig, "fig_tradeoff")
    for lab, g in tr.groupby("label"):
        g = g.copy()
        g["v"] = g["value"].astype(float)
        add_slope(g.sweep.iloc[0], lab, "param", "per_query_median", g["v"], g["per_query_median"])
        if g.ndis_per_query.notna().any():
            add_slope(g.sweep.iloc[0], lab, "param", "ndis_per_query", g["v"],
                      g["ndis_per_query"].astype(float))

# ------------------------------------------------------------- profile / bottleneck
pr = df[df.sweep == "profile"]
if not pr.empty:
    meths = list(pr.groupby("method"))
    fig, axes = plt.subplots(1, len(meths), figsize=(3.5 * len(meths), 2.6), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, (meth, g) in zip(axes, meths):
        g = g.groupby("n")[["t_matmul", "t_topk"]].median().reset_index()
        tot = g.t_matmul + g.t_topk
        ax.stackplot(g.n, g.t_matmul / tot, g.t_topk / tot, labels=["GEMM  $QX^T$", "top-$k$"],
                     alpha=0.8)
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylim(0, 1)
        ax.set_title(meth, fontsize=8)
        ax.set_xlabel("database size $n$")
        ax.set_ylabel("fraction of search time")
        ax.legend(loc="lower left")
    save(fig, "fig_profile_fraction")
    pp = pr.melt(id_vars=["method", "n", "m", "label"], value_vars=["t_matmul", "t_topk"],
                 var_name="part", value_name="sec")
    pp["label"] = pp["method"] + ":" + pp["part"].str.replace("t_", "")
    pp["per_query_median"] = pp["sec"] / pp["m"]
    loglog_plot(pp, "n", "per_query_median", "fig_profile_abs", "database size $n$",
                "time per query [ms]", "profile", err=False, scale_y=1e3)

# --------------------------------------------------- threads (hardware parallelism)
if multi_threads:
    for meth in n.method.unique():
        g = n[n.method == meth].groupby(["n", "variant", "threads"]).per_query_median.median()
        g = g.unstack("threads")
        if g.shape[1] < 2:
            continue
        lo, hi = g.columns.min(), g.columns.max()
        g = (g[lo] / g[hi]).reset_index(name="speedup")
        fig, ax = plt.subplots()
        for var, gg in g.groupby("variant"):
            ax.plot(gg.n, gg.speedup, marker="o", label=f"{meth} {var}".strip())
        ax.axhline(hi / lo, ls="--", color="k", lw=0.8, label=f"ideal ({hi}/{lo})")
        ax.set_xscale("log")
        ax.set_xlabel("database size $n$")
        ax.set_ylabel(f"speed-up {hi}t vs {lo}t")
        ax.legend()
        save(fig, f"fig_threads_{meth}")

# ------------------------------------------------------------------- break-even
rows = []
for th, g in n.groupby("threads"):
    nmax = g.n.max()
    gm = g[g.n == nmax]
    base = gm[gm.method.isin(["faiss_flat"])]
    if base.empty:
        base = gm[gm.method == "brute_numpy"]
    if base.empty:
        continue
    t_exact = base.per_query_median.iloc[0]
    for _, r in gm.iterrows():
        if r.method.startswith("brute") or r.method == "faiss_flat" or pd.isna(r.build_median):
            continue
        saving = t_exact - r.per_query_median
        rows.append(dict(threads=th, n=nmax, method=r.method, variant=r.variant,
                         exact_ref=base.method.iloc[0], t_exact_ms=t_exact * 1e3,
                         t_index_ms=r.per_query_median * 1e3, build_s=r.build_median,
                         recall=r.recall,
                         breakeven_queries=(r.build_median / saving) if saving > 0 else math.inf))
if rows:
    be = pd.DataFrame(rows)
    be.to_csv(os.path.join(args.outdir, "breakeven.csv"), index=False)
    fig, ax = plt.subplots()
    q = np.logspace(0, 8, 200)
    r0 = be.iloc[0]
    ax.plot(q, q * r0.t_exact_ms / 1e3, "k-", label=f"exact ({r0.exact_ref})")
    for _, r in be.iterrows():
        ax.plot(q, r.build_s + q * r.t_index_ms / 1e3,
                label=f"{r.method} {r.variant.split('(')[0]} (m*={r.breakeven_queries:.3g})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of queries served")
    ax.set_ylabel("cumulative time incl. build [s]")
    ax.set_title(f"n = {int(r0.n)}", fontsize=8)
    ax.legend()
    save(fig, "fig_breakeven")

# ------------------------------------------------------- block size (improvement)
bk = df[df.sweep == "block"].copy()
if not bk.empty:
    bk["b"] = bk["value"].astype(float)
    bk = bk.sort_values("b")
    fig, ax = plt.subplots()
    ax.plot(bk.b, bk.per_query_median * 1e3, "o-", color="k", label="total")
    ax.plot(bk.b, bk.t_matmul / bk.m * 1e3, "s-", color=_CMAP[0], label="GEMM")
    ax.plot(bk.b, bk.t_topk / bk.m * 1e3, "^--", color=_CMAP[1], label="top-$k$")
    ax2 = ax.twinx()
    ax2.plot(bk.b, bk.b * bk.n * 4 / 2**20, ":", color="gray")
    ax2.set_ylabel("score buffer $4bn$ [MiB]", color="gray")
    ax2.set_yscale("log")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("query block size $b$")
    ax.set_ylabel("time per query [ms]")
    ax.legend(loc="upper center")
    save(fig, "fig_block")
    bk[["b", "per_query_median", "t_matmul", "t_topk", "m", "peak_alloc_bytes"]].to_csv(
        os.path.join(args.outdir, "block.csv"), index=False)

sl = pd.DataFrame(slopes)
sl.to_csv(os.path.join(args.outdir, "slopes.csv"), index=False)
with open(os.path.join(args.outdir, "slopes.md"), "w") as f:
    f.write(sl.to_markdown(index=False) if hasattr(sl, "to_markdown") else sl.to_string())
print(sl.to_string(index=False))
if rows:
    print("\nBreak-even:\n", be.to_string(index=False))
print(f"\nfigures written to {args.outdir}")
