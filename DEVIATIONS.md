# Deviations log

Every departure from the upstream README / paper setup, with the reason.
Format: date — what — why — impact.

## Project layout
- 2026-11-09 — Work lives in `~/mars-repro` (own git repo); upstream cloned to `~/mars-repro/mars/` and gitignored, pinned by commit hash below. — Keep my code/logs separate from upstream history. — None on results.

## Upstream pin
- Upstream: https://github.com/francescodisalvo05/mars @ `2a755d1d727ca1028de66c4268594b2fae17adfd` ("feat: init project", 2026-09-02). Unmodified (`git status` clean after sync).

## Compute
- 2026-11-09 — All commands run on a Slurm workstation (GPU partition, RTX 5000 Ada 32 GB), issued from the login node via `srun --jobid=<alloc> --overlap`. — Long work runs as batch jobs on GPU nodes. — None on results.

## Environment setup
- 2026-11-09 — `pip install uv` (as specified) failed: Ubuntu 24.04 system Python is "externally managed" (PEP 668). Tried a dedicated venv for uv; failed because `python3-venv`/ensurepip is not installed and needs sudo. Used `python3 -m pip install --user --break-system-packages uv` instead (installs only into `~/.local`; uv is a standalone binary with no Python deps). — Only route without sudo. — None on results; uv version is uv 0.13.7.
- 2026-11-09 — `uv sync --frozen` succeeded unchanged (log: `logs/uv_sync_frozen.log`). No version pins changed. Resolved: Python 3.12.3, torch 2.9.0+cu128, torchvision 0.24.0, timm 1.0.21, medmnist 3.0.2, faiss-cpu 1.12.0, scikit-learn 1.7.2, scipy 1.16.3.
