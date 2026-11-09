# Deviations log

Every departure from the upstream README / paper setup, with the reason.
Format: date — what — why — impact.

## Project layout
- 2026-11-09 — Work lives in `~/mars-repro` (own git repo); upstream cloned to `~/mars-repro/mars/` and gitignored, pinned by commit hash below. — Keep my code/logs separate from upstream history. — None on results.

## Upstream pin
- Upstream: https://github.com/francescodisalvo05/mars @ `2a755d1d727ca1028de66c4268594b2fae17adfd` ("feat: init project", 2026-09-02). Unmodified (`git status` clean after sync).

## Compute
- 2026-11-09 — All commands run on a Slurm workstation (GPU partition, RTX 5000 Ada 32 GB), issued from the login node via `srun --jobid=<alloc> --overlap`. — Long work runs as batch jobs on GPU nodes. — None on results.

## Throughput check (Step 2)
- 2026-11-09 — `create_db.py` has no subset/limit flag. Throughput measured with `scripts/throughput_check.py`, which imports upstream's `load_backbone` and `incremental_extract_cls_tokens_norm` and builds the MedMNIST dataset with upstream's exact arguments (size=224, as_rgb, timm eval transform, batch 512, num_workers 0), restricted to the first N train images. Upstream code unmodified. — Needed a subset to estimate runtime. — Scratch cache only; not used for results.

## Environment setup
- 2026-11-09 — `pip install uv` (as specified) failed: Ubuntu 24.04 system Python is "externally managed" (PEP 668). Tried a dedicated venv for uv; failed because `python3-venv`/ensurepip is not installed and needs sudo. Used `python3 -m pip install --user --break-system-packages uv` instead (installs only into `~/.local`; uv is a standalone binary with no Python deps). — Only route without sudo. — None on results; uv version is uv 0.13.7.
- 2026-11-09 — Data, embeddings and outputs live under `$MARS_ASSETS/` (not `./assets/`), passed as absolute `--root_path/--cache_path/--output_path`. — None on results.
- 2026-11-09 — Pre-created `<root_path>/medmnist/` before any download. — README says MedMNIST "downloads automatically" there, but `medmnist` 3.0.2 raises `RuntimeError: Failed to setup the default root directory` if the root does not exist, and upstream never creates it (`src/data/dataset.py:93-100`). — None on results.
- 2026-11-09 — Long work runs as `sbatch` jobs (scripts in `scripts/slurm/`, logs in `logs/<name>_<jobid>.log`), not `srun` from the session. — A session disconnect killed an interactive `srun` mid-download (chestmnist_224.npz truncated at 1.08/3.89 GB; deleted and re-downloaded). — None on results.
- 2026-11-09 — `uv sync --frozen` succeeded unchanged (log: `logs/uv_sync_frozen.log`). No version pins changed. Resolved: Python 3.12.3, torch 2.9.0+cu128, torchvision 0.24.0, timm 1.0.21, medmnist 3.0.2, faiss-cpu 1.12.0, scikit-learn 1.7.2, scipy 1.16.3.
