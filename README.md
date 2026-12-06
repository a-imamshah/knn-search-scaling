# knn-search-scaling

Theoretical and empirical scaling analysis of **exact vs. approximate k-nearest-neighbour search**
(brute force, IVF, HNSW, IVF-PQ) over SigLIP ViT-B/16 image embeddings of the
[Amazon Berkeley Objects (ABO)](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) catalogue.

Term project for CMP6138 Analysis of Algorithms (PhD, Computer Engineering, Bahçeşehir University).
Embeddings were produced with [abo-image-retrieval](https://github.com/a-imamshah/abo-image-retrieval).

## Key results (n = 394,116 vectors, d = 768, k = 10, Apple M4 MacBook Air, 10 cores)

| Quantity | Predicted | Measured |
|---|---|---|
| Brute-force latency vs. n | slope 1 | 1.007 ± 0.031 (FAISS Flat) |
| IVF distance computations vs. n, nlist = √(nprobe·n) | slope 0.5 | **0.504 ± 0.008** |
| IVF distance computations incl. imbalance factor γ ≈ 1.3 | L + γ·p·n/L | within 2–5% |
| HNSW latency vs. n (n ≥ 32k) | ≈ log n (slope ≈ 0.08) | 0.15 ± 0.06 |
| IVF build vs. n (n ≥ 32k) | ≈ 1 in range (asymptotically 1.5) | 1.07 (FAISS IVF) |

- **Operation count ≠ time:** IVF does 100× fewer distance computations than exact search but is only 5.1× faster.
- **Bottleneck:** in NumPy brute force, top-k selection takes **85%** of the time (GEMM runs at ~1.6 TFLOP/s; selection is single-threaded).
- **Improvement:** copy-free, multi-threaded top-k selection: selection **7.9×** faster, end-to-end **4.0×** faster.
- **Crossovers:** IVF beats exact search from n ≈ 6.7k, HNSW from n ≈ 45k; HNSW beats IVF from n ≈ 230k.
- **Break-even:** building an IVF index pays off after ≈ 23k queries, HNSW after ≈ 208k.
- **Cost–quality:** IVF recall@10 0.68 → 0.94 → 0.998 at nprobe 1 / 8 / 64; IVF-PQ saturates at 0.69 recall with 35× less memory.

All figures and tables are in [`results/figs/`](results/figs), and raw measurements in `results/mt*.csv`.

## Repository layout
```
knnbench/data.py      loading, held-out queries, PCA for the d-sweep
knnbench/methods.py   brute force (NumPy: argpartition / full sort / parallel top-k), IVF (NumPy reference),
                      FAISS Flat / IVF / IVF-PQ / HNSW
knnbench/measure.py   warm-up + repeated timing, memory, environment capture
run_sweeps.py         one-parameter-at-a-time sweeps -> CSV (+ *_env.json with hardware/library versions)
analyze.py            log-log plots, fitted exponents with 95% CI, crossovers, break-even analysis
results/              raw measurements (mt.csv, mt2.csv, mt3.csv) and generated figures (figs/)
report/               IEEE conference report (LaTeX): main.tex, sec_theory.tex, refs.bib, figs/
```

## Data
`data/abo_siglip_b16.npy`: 398,212 × 768 SigLIP B/16 image embeddings (float16, L2-normalised, 612 MB),
one per ABO image. Not included in the repo; produce it with
[abo-image-retrieval](https://github.com/a-imamshah/abo-image-retrieval). 4,096 vectors are held out as
queries (image-to-image search), leaving a database of n = 394,116.

## Setup
```bash
python3 -m venv ~/.venvs/knn && source ~/.venvs/knn/bin/activate
pip install -r requirements.txt
```
Tested with Python 3.14, NumPy 2.5.5, FAISS 1.16.0 (`faiss-cpu`) on macOS (arm64).

## Experiments (each sweep varies ONE parameter)
| Sweep | Varied | Fixed | Purpose |
|---|---|---|---|
| `n` | database size 1k → 394k (×2 grid) | d = 768, k = 10, m = 1000 | main scaling, crossovers, break-even, memory |
| `profile` | n | – | brute-force time split: GEMM vs. top-k selection |
| `block` | query block size 8 → 4096 | full n, 4096 queries | Θ(bn) score buffer, cache vs. RAM |
| `batch` | queries per call 1 → 4096 | n = 100k | memory-bound vs. compute-bound |
| `k` | neighbours 1 → 10,000 | n = 100k | selection: partition vs. sort vs. heap |
| `nprobe` | IVF probes 1 → 256 | n = 100k | recall vs. latency |
| `efsearch` | HNSW beam 10 → 512 | n = 100k | recall vs. latency |

Protocol: 2 warm-up runs, 7 timed repeats (`time.perf_counter`, GC off), median and IQR reported;
index builds repeated 3×. Besides time, the hardware-independent number of **distance computations
per query** is recorded (FAISS `indexIVF_stats` / `hnsw_stats`).

## Reproduce
```bash
# 1) main n-sweep (~20 min)
python run_sweeps.py --emb data/abo_siglip_b16.npy --sweeps n --out results/mt.csv
# 2) bottleneck, block size, batch, k, cost-quality sweeps (~30 min)
python run_sweeps.py --emb data/abo_siglip_b16.npy --sweeps profile block nprobe batch efsearch k --out results/mt2.csv
# 3) improvement: parallel top-k (~5 min)
python run_sweeps.py --emb data/abo_siglip_b16.npy --sweeps profile k --topk-variants partition parallel \
    --methods brute_numpy brute_numpy_parallel faiss_flat --out results/mt3.csv
# figures, slopes, break-even
python analyze.py results/mt.csv results/mt2.csv results/mt3.csv --outdir results/figs --fit-min-n 32768
```
On macOS, prefix long runs with `caffeinate -i` so the machine does not sleep. If the same
configuration appears in several CSVs, `analyze.py` keeps the row from the last file given.

Smoke test without data or FAISS:
```bash
python run_sweeps.py --methods brute_numpy brute_numpy_sort ivf_numpy --sweeps n k profile \
    --synthetic-n 32768 --n-min 2048 --n-fixed 16384 --repeats 3 --out results/test.csv
```

## Report
The full report is in [`report/`](report) (IEEE conference format, `IEEEtran`). To build it, upload
`main.tex`, `sec_theory.tex`, `refs.bib` and `figs/` to Overleaf (IEEEtran is built in) or run
`latexmk -pdf main.tex` in `report/`.

## Acknowledgment and AI assistance
Claude Opus 5.5 (Anthropic) was used as an AI assistant for brainstorming, for help with coding, and for drafting
the text of the report.
The author chose the topic, ran all experiments on his own computer, checked the results, and is
responsible for the content.

## Citation
```
A. I. Shah, "knn-search-scaling: Theoretical and empirical scaling of exact and approximate k-NN search,"
GitHub repository, 2026. [Online]. Available: https://github.com/a-imamshah/knn-search-scaling
```

## License
MIT
