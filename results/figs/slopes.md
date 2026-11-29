| sweep       | series                       | x     | y                | range    |   slope |   ci95 |     r2 |   points |
|:------------|:-----------------------------|:------|:-----------------|:---------|--------:|-------:|-------:|---------:|
| n           | brute_numpy                  | n     | per_query_median | all      |   0.977 |  0.046 | 0.9967 |       10 |
| n           | brute_numpy                  | n     | per_query_median | n>=32768 |   1.078 |  0.222 | 0.9876 |        5 |
| n           | faiss_flat                   | n     | per_query_median | all      |   0.999 |  0.018 | 0.9995 |       10 |
| n           | faiss_flat                   | n     | per_query_median | n>=32768 |   1.007 |  0.031 | 0.9997 |        5 |
| n           | faiss_hnsw                   | n     | per_query_median | all      |   0.432 |  0.1   | 0.925  |       10 |
| n           | faiss_hnsw                   | n     | per_query_median | n>=32768 |   0.154 |  0.056 | 0.962  |        5 |
| n           | faiss_ivf [fixed]            | n     | per_query_median | all      |   0.565 |  0.101 | 0.9544 |       10 |
| n           | faiss_ivf [fixed]            | n     | per_query_median | n>=32768 |   0.807 |  0.204 | 0.9813 |        5 |
| n           | faiss_ivf [sqrt]             | n     | per_query_median | all      |   0.52  |  0.076 | 0.9689 |       10 |
| n           | faiss_ivf [sqrt]             | n     | per_query_median | n>=32768 |   0.584 |  0.032 | 0.9991 |        5 |
| n           | faiss_ivfpq [fixed]          | n     | per_query_median | all      |   0.22  |  0.043 | 0.9458 |       10 |
| n           | faiss_ivfpq [fixed]          | n     | per_query_median | n>=32768 |   0.251 |  0.147 | 0.9075 |        5 |
| n           | faiss_ivfpq [sqrt]           | n     | per_query_median | all      |   0.241 |  0.077 | 0.8678 |       10 |
| n           | faiss_ivfpq [sqrt]           | n     | per_query_median | n>=32768 |   0.44  |  0.262 | 0.9046 |        5 |
| n           | ivf_numpy [sqrt]             | n     | per_query_median | all      |   0.294 |  0.078 | 0.9034 |       10 |
| n           | ivf_numpy [sqrt]             | n     | per_query_median | n>=32768 |   0.443 |  0.118 | 0.9794 |        5 |
| n           | brute_numpy                  | n     | ndis_per_query   | all      |   1     |  0     | 1      |       10 |
| n           | brute_numpy                  | n     | ndis_per_query   | n>=32768 |   1     |  0     | 1      |        5 |
| n           | faiss_flat                   | n     | ndis_per_query   | all      |   1     |  0     | 1      |       10 |
| n           | faiss_flat                   | n     | ndis_per_query   | n>=32768 |   1     |  0     | 1      |        5 |
| n           | faiss_hnsw                   | n     | ndis_per_query   | all      |   0.092 |  0.055 | 0.6534 |       10 |
| n           | faiss_hnsw                   | n     | ndis_per_query   | n>=32768 |  -0.035 |  0.012 | 0.9684 |        5 |
| n           | faiss_ivf [fixed]            | n     | ndis_per_query   | all      |   0.438 |  0.066 | 0.967  |       10 |
| n           | faiss_ivf [fixed]            | n     | ndis_per_query   | n>=32768 |   0.545 |  0.108 | 0.9884 |        5 |
| n           | faiss_ivf [sqrt]             | n     | ndis_per_query   | all      |   0.415 |  0.056 | 0.9737 |       10 |
| n           | faiss_ivf [sqrt]             | n     | ndis_per_query   | n>=32768 |   0.504 |  0.008 | 0.9999 |        5 |
| n           | faiss_ivfpq [fixed]          | n     | ndis_per_query   | all      |   0.438 |  0.066 | 0.967  |       10 |
| n           | faiss_ivfpq [fixed]          | n     | ndis_per_query   | n>=32768 |   0.545 |  0.108 | 0.9884 |        5 |
| n           | faiss_ivfpq [sqrt]           | n     | ndis_per_query   | all      |   0.415 |  0.056 | 0.9737 |       10 |
| n           | faiss_ivfpq [sqrt]           | n     | ndis_per_query   | n>=32768 |   0.504 |  0.008 | 0.9999 |        5 |
| n           | ivf_numpy [sqrt]             | n     | ndis_per_query   | all      |   0.418 |  0.057 | 0.9732 |       10 |
| n           | ivf_numpy [sqrt]             | n     | ndis_per_query   | n>=32768 |   0.505 |  0.015 | 0.9997 |        5 |
| n_build     | faiss_flat                   | n     | build_median     | all      |   1.054 |  0.035 | 0.9983 |       10 |
| n_build     | faiss_hnsw                   | n     | build_median     | all      |   1.157 |  0.113 | 0.9859 |       10 |
| n_build     | faiss_ivf [fixed]            | n     | build_median     | all      |   1.247 |  0.243 | 0.9459 |       10 |
| n_build     | faiss_ivf [sqrt]             | n     | build_median     | all      |   1.321 |  0.101 | 0.9913 |       10 |
| n_build     | faiss_ivfpq [fixed]          | n     | build_median     | all      |   0.754 |  0.151 | 0.9432 |       10 |
| n_build     | faiss_ivfpq [sqrt]           | n     | build_median     | all      |   0.778 |  0.152 | 0.9458 |       10 |
| n_build     | ivf_numpy [sqrt]             | n     | build_median     | all      |   0.892 |  0.088 | 0.9856 |       10 |
| n_mem       | brute_numpy                  | n     | index_bytes      | all      |   1     |  0     | 1      |       10 |
| n_mem       | faiss_flat                   | n     | index_bytes      | all      |   1     |  0     | 1      |       10 |
| n_mem       | faiss_hnsw                   | n     | index_bytes      | all      |   1     |  0     | 1      |       10 |
| n_mem       | faiss_ivf [fixed]            | n     | index_bytes      | all      |   0.996 |  0.002 | 1      |       10 |
| n_mem       | faiss_ivf [sqrt]             | n     | index_bytes      | all      |   0.996 |  0.001 | 1      |       10 |
| n_mem       | faiss_ivfpq [fixed]          | n     | index_bytes      | all      |   0.619 |  0.063 | 0.9848 |       10 |
| n_mem       | faiss_ivfpq [sqrt]           | n     | index_bytes      | all      |   0.623 |  0.078 | 0.977  |       10 |
| n_mem       | ivf_numpy [sqrt]             | n     | index_bytes      | all      |   0.996 |  0.001 | 1      |       10 |
| k           | brute_numpy                  | k     | per_query_median | all      |   0.18  |  0.188 | 0.757  |        5 |
| k           | brute_numpy_parallel         | k     | per_query_median | all      |   0.073 |  0.058 | 0.8426 |        5 |
| k           | brute_numpy_sort             | k     | per_query_median | all      |   0.001 |  0.001 | 0.5662 |        5 |
| k           | faiss_flat                   | k     | per_query_median | all      |   0.095 |  0.187 | 0.4678 |        5 |
| batch       | brute_numpy                  | mval  | per_query_median | all      |  -0.233 |  0.151 | 0.7578 |        7 |
| batch       | faiss_flat                   | mval  | per_query_median | all      |  -0.488 |  0.245 | 0.8392 |        7 |
| batch       | faiss_hnsw                   | mval  | per_query_median | all      |  -0.045 |  0.034 | 0.705  |        7 |
| batch       | faiss_ivf                    | mval  | per_query_median | all      |  -0.092 |  0.079 | 0.6396 |        7 |
| batch_total | brute_numpy                  | mval  | t_median         | all      |   0.767 |  0.151 | 0.9714 |        7 |
| batch_total | faiss_flat                   | mval  | t_median         | all      |   0.512 |  0.245 | 0.8519 |        7 |
| batch_total | faiss_hnsw                   | mval  | t_median         | all      |   0.955 |  0.034 | 0.9991 |        7 |
| batch_total | faiss_ivf                    | mval  | t_median         | all      |   0.908 |  0.079 | 0.9943 |        7 |
| efsearch    | faiss_hnsw                   | param | per_query_median |          |   0.761 |  0.058 | 0.9956 |        7 |
| efsearch    | faiss_hnsw                   | param | ndis_per_query   |          |   0.677 |  0.052 | 0.9956 |        7 |
| nprobe      | faiss_ivf [nlist=894]        | param | per_query_median |          |   0.786 |  0.076 | 0.9886 |        9 |
| nprobe      | faiss_ivf [nlist=894]        | param | ndis_per_query   |          |   0.626 |  0.116 | 0.9587 |        9 |
| nprobe      | faiss_ivfpq [nlist=894]      | param | per_query_median |          |   0.292 |  0.103 | 0.8652 |        9 |
| nprobe      | faiss_ivfpq [nlist=894]      | param | ndis_per_query   |          |   0.626 |  0.116 | 0.9587 |        9 |
| nprobe      | ivf_numpy [nlist=894]        | param | per_query_median |          |   0.946 |  0.094 | 0.9877 |        9 |
| nprobe      | ivf_numpy [nlist=894]        | param | ndis_per_query   |          |   0.623 |  0.121 | 0.9553 |        9 |
| profile     | brute_numpy_parallel:matmul  | n     | per_query_median | all      |   0.993 |  0.024 | 0.9991 |       10 |
| profile     | brute_numpy_parallel:topk    | n     | per_query_median | all      |   0.881 |  0.081 | 0.9873 |       10 |
| profile     | brute_numpy_partition:matmul | n     | per_query_median | all      |   1.003 |  0.046 | 0.9969 |       10 |
| profile     | brute_numpy_partition:topk   | n     | per_query_median | all      |   0.971 |  0.046 | 0.9966 |       10 |
| profile     | brute_numpy_sort:matmul      | n     | per_query_median | all      |   1.011 |  0.047 | 0.9968 |       10 |
| profile     | brute_numpy_sort:topk        | n     | per_query_median | all      |   1.126 |  0.009 | 0.9999 |       10 |