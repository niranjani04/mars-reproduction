# Seed analysis

Benchmark `derma_semantic`, layer 11. Paper value = mean of 3 runs (seeds unknown). AUROC in %.

| method | cache | seeds | per-seed mean ± std | min–max seed | #3-seed subsets | subset-mean min–max | paper | subsets with mean ≥ paper | paper percentile |
|---|---|---|---|---|---|---|---|---|---|
| mars | prenorm | 10 | 56.57 ± 1.73 | 54.31–59.27 | 120 | 54.55–58.60 | 59.24 | 0/120 | 100.0 |
| ae | postnorm | 10 | 49.45 ± 2.94 | 45.96–54.41 | 120 | 46.59–52.96 | 50.9 | 19/120 | 84.2 |
