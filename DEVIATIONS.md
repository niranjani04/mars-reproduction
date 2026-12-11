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

## Extraction (Step 3)
- 2026-11-09 — All six extractions run in one Slurm job (`scripts/slurm/extract_all.sbatch`), three concurrent lanes on one GPU: chest pre-norm | chest post-norm | the four small caches in sequence. Commands are the README's `create_db.py` calls with absolute paths. The job refuses to extract if the Step 2 throughput extrapolates to > 2 h for all six caches run back to back (user's rule); then it leaves `results/extraction/GATE_STOPPED_<job>.txt`. — Unattended run while the user is away. — None on results.

- 2026-11-09 — First extraction job (287228) failed: `chestmnist postnorm` was SIGKILLed (exit 137) after 59 s. The job had no `--mem`, so it got the partition default of 1 GB/CPU = 8 GB, and two concurrent chestmnist processes each load the full 224px image arrays (`chestmnist_224.npz` is 3.9 GB compressed). Fixed by adding `#SBATCH --mem=64G` to all job scripts; resubmitted as 287280 (extraction) and 287281 (benchmarks). The failed record is kept in `results/extraction/superseded_287228/`. — My job-script error. — None on results; the caches are rewritten from scratch.
- 2026-11-09 — Step 2 measurement (`results/throughput/chestmnist_vit_s16_n4096.json`): 393.2 images/s on the first 4,096 chestmnist train images (RTX 5000 Ada, batch 512, num_workers 0). The sequential estimate for all six caches is 651 s, below the 2 h gate, so no subsample or backbone change was needed. Download times are recorded separately in `results/throughput/download_medmnist.json`.

- 2026-11-09 — The Step 2 estimate was badly wrong. Rerun job 287280 finished all six caches with exit 0, but **chestmnist took 7,831 s (130.5 min) per cache**, against the 285 s per cache I extrapolated. The small datasets took 13–23 min each, and the whole job took 2 h 11 min (19:21 → 21:32). So the real run exceeded the user's 2 h threshold even though the gate passed. Likely cause, not verified: the throughput test ran one extraction alone, while the real job ran three lanes at once on 8 CPU cores, and upstream loads images single-process (`num_workers=0`), so lanes compete for CPU-bound preprocessing and the GPU starves. For future extraction, re-measure under the same concurrency, or run one lane at a time. Per-cache records: `results/extraction/*.json`.

## Benchmarks (Step 4)
- 2026-11-09 — Seeds 0, 1, 2. — Paper says "three runs" but gives no seeds; `main.py` default is 2342342. — Seed-dependent methods (mars, ae, msp, odin, vim) may differ from the paper's seeds; knn, mahalanobis, pca_residual, ocsvm do not use the seed, so their 3 runs are identical by construction.
- 2026-11-09 — `--output_path` set to `$ASSETS/output/<cache>` (prenorm / postnorm) instead of one `./assets/output`. — Upstream result and AE-checkpoint paths encode backbone, train dataset, method, layer and seed but not the cache, `--normalize` or `--exclude_classes` (`main.py:202-214`, `src/project.py:44-46`); one shared output dir would make a later pre/post grid overwrite results and silently reuse the wrong AE checkpoint (`--load_projection` is on by default). — None on this week's runs.
- 2026-11-09 — Second baseline tier runs as `pca_residual msp odin ocsvm` (ocsvm moved last). — RBF OCSVM on 78,468 chest training vectors is the slowest baseline; putting it last keeps it from blocking the others. — Order only.

## Pre-Thursday checks (job 287729, existing caches only)
- 2026-11-09 — MaRS (pre-norm) and AE (post-norm) on dermatoscopy were extended to seeds 0–9. The main results table still aggregates seeds 0–2 only (`collect_results.py --seeds`, default `0 1 2`), matching the paper's three-run protocol. Seeds 3–9 feed only `results/seed_analysis/`. The paper reports a 3-run mean with no seeds and no std (p.5; Table 1 caption).
- 2026-11-09 — The ChestMNIST label mechanism is confirmed (`results/label_check/chestmnist.json`). In every split of both caches the cached label vector equals the first N entries of the flattened [N,14] label matrix. Upstream therefore derives `num_classes = 2`.

## Fresh-clone check (job 290174)
- 2026-11-10 — `scripts/slurm/fresh_clone_check.sbatch`: new clone of upstream at the pinned commit in `$ASSETS/scratch/fresh_clone_<job>/`, new `.venv` from `uv sync --frozen`, one MaRS run (pre-norm cache, chest_cs, seed 0, last layer) into an empty output dir so the AE is retrained rather than reloaded (`--load_projection` is on by default), compared field by field with the existing result (`scripts/compare_results_json.py`, output in `results/fresh_clone/`). — Tests that results do not depend on state accumulated in the working clone. — Not tested: embedding extraction (existing caches reused), other hardware. The uv package cache in `~/.cache/uv` is shared with the first install, so identical wheels are reused; the environment itself is new.
- 2026-11-10 — Outcome (`results/fresh_clone/comparison_290174.json`): fresh clone HEAD = pin; `diff -rq` against the working clone found no differences in tracked files; `uv sync --frozen` installed 72 packages; the run logged "Projection's ckpt not found" and retrained the AE (val MSE 0.552948, same as the original run's log). AUROC, AUPR and FPR95 are bit-identical to the existing result (AUROC 0.939170709448746). Only `latency` differs (1.18 s vs 1.43 s), a wall-clock timing field, not a metric.

## Reporting
- 2026-11-09 — `report/progress_report.pdf` is built by `report/build_pdf.py` with `uv run --with reportlab`, a temporary overlay that leaves `uv.lock` and the project environment unchanged. Every number in it is read from `results/*.csv` and `results/*/*.json`. — reportlab is not an upstream dependency. — None on results.

## Code findings (README vs source; no code changed)
- `src/data/dataset.py:101` flattens labels with `ds.labels.reshape(-1,)`. chestmnist is multi-label (labels shape [N,14]); medmnist `__getitem__` then returns `labels[index]` of the flattened array, i.e. the 0/1 value of disease `index % 14` of image `index // 14`. Cached chestmnist labels are therefore not per-image labels. Label-free methods (mars, ae, knn, pca_residual, ocsvm) are unaffected; label-using methods (mahalanobis, msp, odin, vim) on the chest benchmark train on these labels. Reproduced as-is (upstream behaviour); to be discussed in the report.
- OOD set for chest X-ray is the pneumoniamnist **train** split (4,708 images), not test (`src/data/utils.py:171-175`). The README does not say this; the paper does (p.5, Datasets).
- `--post_norm_last` replaces only the last cached layer with the final-LayerNorm output (`src/data/utils.py:86-96`); layers 0-10 are identical in both caches.
- MaRS/AE: the AE maps the selected `--layer` CLS token to the **last** layer's CLS token (`src/project.py:108-109`); with the default layer they coincide. Relevant to the planned layer sweep.
- ODIN perturbs embeddings, not input images (`src/detectors/confidence.py:148-173`).
- `create_db.py` / `main.py` default `--backbone` is `vit_b16`, not the README's `vit_s16`; we always pass `--backbone vit_s16` explicitly.
- Paper Table 1 reports AUROC per benchmark only; AUPR and FPR@95 are reported only averaged over all benchmarks including MIDOG, so per-benchmark AUPR/FPR@95 are "not reported".

## Environment setup
- 2026-11-09 — `pip install uv` (as specified) failed: Ubuntu 24.04 system Python is "externally managed" (PEP 668). Tried a dedicated venv for uv; failed because `python3-venv`/ensurepip is not installed and needs sudo. Used `python3 -m pip install --user --break-system-packages uv` instead (installs only into `~/.local`; uv is a standalone binary with no Python deps). — Only route without sudo. — None on results; uv version is uv 0.13.7.
- 2026-11-09 — Data, embeddings and outputs live under `$MARS_ASSETS/` (not `./assets/`), passed as absolute `--root_path/--cache_path/--output_path`. — None on results.
- 2026-11-09 — Pre-created `<root_path>/medmnist/` before any download. — README says MedMNIST "downloads automatically" there, but `medmnist` 3.0.2 raises `RuntimeError: Failed to setup the default root directory` if the root does not exist, and upstream never creates it (`src/data/dataset.py:93-100`). — None on results.
- 2026-11-09 — Long work runs as `sbatch` jobs (scripts in `scripts/slurm/`, logs in `logs/<name>_<jobid>.log`), not `srun` from the session. — A session disconnect killed an interactive `srun` mid-download (chestmnist_224.npz truncated at 1.08/3.89 GB; deleted and re-downloaded). — None on results.
- 2026-11-09 — `uv sync --frozen` succeeded unchanged (log: `logs/uv_sync_frozen.log`). No version pins changed. Resolved: Python 3.12.3, torch 2.9.0+cu128, torchvision 0.24.0, timm 1.0.21, medmnist 3.0.2, faiss-cpu 1.12.0, scikit-learn 1.7.2, scipy 1.16.3.

## Contribution experiments (from 2026-12-10; see PREREGISTRATION.md)
- 2026-12-10 — Pre-registration committed (`7e1fac4`) before any contribution job was submitted.
- 2026-12-10 — **Label fix (Experiment 1).** `scripts/make_binlabel_cache.py` builds `embeddings_{prenorm,postnorm}_binlabel/`: the ChestMNIST embedding files are symlinks to the original caches (features unchanged), and `{split}_labels.npy` is replaced by the binary label "any of the 14 findings present" read from `chestmnist_224.npz`. The script first asserts that the cached labels equal upstream's flattened prefix (same image order). PneumoniaMNIST is symlinked unchanged. — Gives the label-using baselines real per-image supervision with the smallest change: same ID images, same features, same methods. A multi-label head would change the methods; dropping multi-finding images would change the ID set and MaRS's numbers. — Deliberate deviation from the paper's (corrupted) chest protocol; upstream code unchanged.
- 2026-12-10 — **Normalisation audit (Experiment 2).** `run_grid.sh` gained `--out_tag` and `--extra`: runs with a non-default `--normalize` write to `output/<cache>_nostd` (mars/ae) or `output/<cache>_std` (baselines), so they never share a result file or autoencoder checkpoint with default runs. `collect_results.py` labels such runs `<cache>_std` / `<cache>_nostd`. — Upstream output paths do not encode `--normalize`. — None on existing results (default runs keep their labels).
- 2026-12-10 — Deterministic methods (Mahalanobis++, Residual, kNN) run once (seed 0) in the audit; MaRS/AE seeds 0–2. — Their results do not depend on the seed (verified: identical across seeds 0–2 in all 54 reproduction runs).
- 2026-12-10 — Slurm memory per job lowered to 24 GB (runs) / 40 GB (extraction) after submission, so two jobs can run at once under the per-user QOS. — Cluster limit. — None on results.
- 2026-12-10 — **Backbones (Experiment 5).** Extraction for `vit_b16`, `dinov3_s16`, `dinov3_b16` uses upstream `create_db.py` via `extract_all.sbatch` with `FORCE=1` (skips the 2 h throughput gate, which was calibrated for vit_s16). — Deadline. — None on results.
- 2026-12-10 — `dinov3_b16` ChestMNIST pre-norm extraction hit CUDA out-of-memory (job 364514): `extract_all.sbatch` runs three extractions in parallel on one GPU, and the B-scale DINOv3 model does not fit three times. Re-extracted alone with `scripts/slurm/extract_one.sbatch` (job 364678); `contrib_backbone_runs` for dinov3_b16 rewired to depend on it. — GPU memory. — None on results (same `create_db.py`, same arguments).
- 2026-12-10 — `report/build_full_report.py` Part II now filters `results.csv`/`runs.csv` to the paper-protocol cache (MaRS pre-norm, others post-norm, ViT-S/16). — The contribution added other caches and backbones to these files; without the filter Part II picked an arbitrary row per (method, benchmark). — Fixes the report; no result changed.

## MIDOG (added 2026-12-11; jobs 365294, 365295, 365296)
- Descoped in November (20 Nov cut-off), reinstated on 11 Dec after the contribution was done. Not pre-registered; it is a reproduction of the paper protocol, not a contribution experiment.
- Data: OpenMIBOOD (commit b4f3162) MIDOG scripts run unchanged (`download_midog.py`, `download_midog_ccagt.py`, `download_midog_fnac2019.py`). Only change: the 504 MIDOG++ figshare files were pre-fetched in parallel with curl into the folder the script uses; the script then skips them. All 69,357 images listed in the 28 split files exist.
- Python env for these scripts: separate venv (`mars-assets/omb-venv`, unpinned requests, gdown, tqdm, SimpleITK, pillow, numpy, opencv-python-headless) because OpenMIBOOD ships no lockfile.
- Column aggregation: the paper does not say how its MIDOG cs/near/far columns combine splits. We use the unweighted mean over splits (cs: 1b, 1c; near: 2, 3, 4, 5, 6a, 6b, 7; far: ccagt, fnac2019). All four deterministic baselines then match the paper to 0.01 in all three columns, which supports this reading.
- Paper Wilcoxon (†) reproduced as 3 seeds × 5 columns = 15 pairs, two-sided, Mahalanobis++ value repeated across seeds. Result in `results/midog/summary.md`.
- Contribution experiments on MIDOG: pre-registered as PREREGISTRATION Amendment 2 (H14, H15) and run 11 Dec (jobs 365389, 365390, analysis 365566). The label fix does not apply (MIDOG labels are 3 integer classes, read correctly). The std audit and backbones use the same 4-setting grid as Exp 2/2b, 3 seeds; the layer sweep is ViT-S only, Mahalanobis++ seed 0. Results: results/midog/contribution.md.

## Experiment 7: same-layer MaRS (added 2026-12-11; PREREGISTRATION Amendment 3; job 366250)
- Upstream trains the autoencoder to map layer `--layer` onto the last-layer slot. `scripts/main_samelayer.py` copies layer `--layer` into that slot right after the embeddings are loaded, then runs upstream `main.py` unchanged, so input and target are the same layer. Outputs in a separate tree (`output/prenorm_samelayer`). `run_grid.sh` gained a `MAIN` override to call the wrapper. — Tests MaRS with the residual in the middle layer, which upstream cannot do. — Not a change to MaRS as published; reported as a variant.
