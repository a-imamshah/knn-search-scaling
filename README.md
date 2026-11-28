# knn-search-scaling

Scaling of exact vs. approximate k-NN search over SigLIP image embeddings (CMP6138 Analysis of Algorithms term project, Bahçeşehir University).
Embeddings were produced with [abo-image-retrieval](https://github.com/a-imamshah/abo-image-retrieval).

Theoretical and empirical complexity analysis of exact (brute force), IVF, HNSW and IVF-PQ
nearest-neighbour search on SigLIP ViT-B/16 embeddings of the Amazon Berkeley Objects (ABO) catalogue.

```
knnbench/data.py      loading, held-out queries, PCA for the d-sweep
knnbench/methods.py   brute force (NumPy, 2 top-k strategies), IVF (NumPy reference), FAISS Flat/IVF/IVF-PQ/HNSW
knnbench/measure.py   warm-up + repeated timing, memory, environment capture
run_sweeps.py         one-parameter-at-a-time sweeps -> CSV (+ *_env.json with hardware/library versions)
analyze.py            log-log plots, fitted exponents with 95% CI, break-even analysis
report/               IEEE LaTeX: main.tex, sec_theory.tex (Sections II-III), refs.bib
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Put the embeddings at `data/abo_siglip_b16.npy` (float32, shape `N x 768`). `.npz` and `.parquet` files
with an `embedding` column also work. 4096 image embeddings are held out as queries (image-to-image search). Optional: pass SigLIP text embeddings with
`--query-emb` to benchmark text-to-image retrieval instead.

## Experiments (each sweep varies ONE parameter)
| sweep | varied | fixed | methods |
|---|---|---|---|
| `n` | database size 1k to N (x2 grid) | d=768, k=10, m=1000 | all; IVF with `nlist=sqrt(nprobe n)` **and** fixed nlist=1024 |
| `d` | 32 to 768 (PCA) | n=100k, k=10 | brute force, faiss flat, HNSW |
| `k` | 1 to 10000 | n=100k | argpartition vs full sort vs FAISS heap |
| `batch` | query batch 1 to 4096 | n=100k | GEMV to GEMM (roofline) |
| `nprobe` | 1 to 256 | n=100k, nlist fixed | IVF (recall vs latency) |
| `efsearch` | 10 to 512 | n=100k | HNSW (recall vs latency) |
| `profile` | n | - | brute-force time split: GEMM vs top-k |

```bash
# all sweeps, all threads
python run_sweeps.py --emb data/abo_siglip_b16.npy --sweeps all --out results/mt.csv
# hardware-parallelism comparison: single thread
python run_sweeps.py --emb data/abo_siglip_b16.npy --sweeps n batch profile --threads 1 --out results/1t.csv
# figures + slope table + break-even
python analyze.py results/mt.csv results/1t.csv --outdir results/figs
```
Use `--build-repeats 1` if HNSW builds at full n are slow. Use `--sweeps n --methods faiss_flat faiss_ivf` etc. to rerun parts.
Rows are appended to the CSV as they finish, so an interrupted run keeps its data.

Measurement protocol: 2 warm-up runs, 7 timed repeats (`time.perf_counter`, GC off), median and IQR reported;
index builds repeated 3x. Besides time, the hardware-independent number of **distance computations per query**
is recorded (FAISS `indexIVF_stats` / `hnsw_stats`) so it can be compared with the derived formulas directly.
Close other programs and keep the laptop on mains power while measuring.

## Smoke test (no data, no FAISS)
```bash
python run_sweeps.py --methods brute_numpy brute_numpy_sort ivf_numpy --sweeps n k batch nprobe profile \
    --synthetic-n 32768 --n-min 2048 --n-fixed 16384 --repeats 3 --out results/smoke.csv
python analyze.py results/smoke.csv --outdir results/smoke_figs --fit-min-n 8192
```
