# Reproducing MaRS, plus four checks of the comparison

Course project, *CBIO7401-001 Deep Learning in Biomedicine and Personalized Medicine* by Prof. Imran Razaak (MBZUAI, Fall 2026).

This project reproduces **MaRS** (Di Salvo, Doerrich, Ledig, *MaRS: Robust OOD Detection via Mahalanobis Residual Scoring*, MICCAI 2026, [arXiv:2606.22649](https://arxiv.org/abs/2606.22649); code [francescodisalvo05/mars](https://github.com/francescodisalvo05/mars), Apache-2.0). It then tests whether the paper's comparison with the baselines is fair. MaRS feeds frozen ViT features into a small autoencoder and scores the reconstruction residual with a Mahalanobis distance.

**Report:** [`report/MaRS_report.pdf`](report/MaRS_report.pdf) (10 pages), the final project report.

**Detailed write-up:** [`report/mars_reproduction_report.pdf`](report/mars_reproduction_report.pdf) (19 pages), with every table, check and verdict. Every number in both is read from the result files in `results/`.

## Results in brief

- **Reproduction**: all five Table 1 columns (chest X-ray covariate shift, dermatoscopy semantic shift, MIDOG covariate / near / far), 9 methods, seeds 0–2.
  - Chest X-ray matches the paper (MaRS 94.00).
  - Every deterministic baseline matches the paper to 0.01.
  - MaRS is about 3 points low on dermatoscopy (56.27 vs 59.24), and no 3-seed subset of 10 seeds reaches the paper's value.
  - Over all five columns MaRS ranks second (85.21 vs Mahalanobis++ 85.34). The paper's significance test gives p = 0.89.
- **Contribution 1: label bug.** Upstream's chest X-ray labels are corrupted (95% one class), so MSP/ODIN/ViM are trained on near-random targets. With a corrected "any finding" label they get *worse*, and the paper's ranking holds.
- **Contribution 2: fairness audit.** In the code, only MaRS standardises its features, and this one switch moves results by 4–11 points. With equal preprocessing, MaRS keeps a 0.3–0.9 point lead on chest X-ray but falls about 5 points behind on dermatoscopy.
- **Contribution 3: four backbones** (ViT-S/B, DINOv3-S/B). Under equal preprocessing, the chest lead holds only with ViT, and the skin lead is gone on every backbone.
- **Contribution 4: input-layer sweep.** As published, MaRS's autoencoder always rebuilds the last layer, and feeding it a middle layer gains at most 1.8 points. Mahalanobis++ at a middle layer reaches 99.08 on chest and 70.92 on skin.
- **Contribution 5: same-layer MaRS.** With the autoencoder reading *and* rebuilding a middle layer, chosen on the other benchmarks, MaRS gains +4.8 on chest and +6–7 on MIDOG covariate and near-OOD. At each method's best layer it only ties Mahalanobis++ on chest (+0.18) and trails it elsewhere: most of the gain comes from the layer, not the residual step.
- **MIDOG**: the same checks with 3 seeds. No consistent MaRS lead (5 of 12 fair cells). Mahalanobis++ at layer 3 gains about 7 points. The residual-spectrum mechanism partly holds (ratio 1.75, paper 1.64).

Hypotheses were committed in [`PREREGISTRATION.md`](PREREGISTRATION.md) before each set of runs: 17 predictions, of which 8 held, 3 held in part and 6 were wrong. All are reported as written. Every departure from the paper or upstream code is listed in [`DEVIATIONS.md`](DEVIATIONS.md).

## Use of AI assistance

Claude Code (Anthropic) was used throughout this project to help write the analysis scripts, Slurm jobs and report generator, and to run and monitor the experiments. All numbers come from the committed result files and none is typed by hand. The author is responsible for the content.

## Layout

| Path | Contents |
|---|---|
| `scripts/` | Run grid (`run_grid.sh`), analyses (`contribution_analysis.py`, `residual_spectrum.py`, `midog_*`), result collection |
| `scripts/slurm/` | One sbatch file per stage, in the order listed in Appendix A of the report |
| `results/` | Derived tables and JSON (`results/contribution/summary.md`, `results/midog/summary.md`, `results/midog/contribution.md`) |
| `report/` | Final report (`MaRS_report.pdf`), detailed write-up and its builder (`build_full_report.py`), final-report figure scripts in `final/` |
| `mars/` | Upstream clone (not vendored; commit pinned in `DEVIATIONS.md`) |

## Reproducing

### A. Regenerate every table from the committed run results (no GPU, minutes)

`results/run_outputs.tar.gz` (1.6 MB) holds the result JSON, manifest and log of every run (7,270 result/manifest files, 3,643 logs; model weights are not included). From the repo root, with the upstream environment set up (step B1):

```bash
mkdir -p /tmp/mars-runs && tar -xzf results/run_outputs.tar.gz -C /tmp/mars-runs
export MARS_ASSETS=/tmp/mars-runs
cd mars
uv run python ../scripts/collect_results.py                     # reproduction tables (results/results.md, runs.csv)
uv run --with matplotlib python ../scripts/contribution_analysis.py --logs /tmp/mars-runs/logs/runs   # Experiments 1-6
uv run python ../scripts/samelayer_analysis.py                  # Experiment 7
uv run python ../scripts/midog_analysis.py                      # MIDOG columns of Table 1
uv run python ../scripts/midog_contrib_analysis.py              # MIDOG contribution
```

Regenerating from the archive alone reproduces `runs.csv`, `results/contribution/summary.md`, `label_fix.csv`, `samelayer.md` and both MIDOG summaries exactly (checked 12 Dec 2026). The residual-spectrum analysis retrains autoencoders and needs the cached features (B3); its outputs are committed in `results/residual_spectrum*/`.

### B. Re-run everything from the public data (GPU)

1. Clone upstream MaRS into `mars/` at the commit in `DEVIATIONS.md` (`2a755d1`) and run `uv sync --frozen` there.
2. Set `export MARS_ASSETS=/path/to/mars-assets` (data, cached features, outputs; about 70 GB without MIDOG). Clone this repo to `~/mars-repro`, or `export REPO=/path/to/repo`; `UV` can point at another `uv` binary. Submit every job from the repo root.
3. Data and features: `prep_data_and_throughput.sbatch` (MedMNIST download), `extract_all.sbatch` (pre- and post-norm caches; `BACKBONE=` for ViT-B and DINOv3, `extract_one.sbatch` for a single cache).
4. Reproduction: `benchmarks.sbatch`, then `thursday_checks.sbatch` (ten-seed study, label check) and `fresh_clone_check.sbatch`.
5. Contribution (see `PREREGISTRATION.md`): `contrib_labelfix.sbatch`, `contrib_normaudit.sbatch`, `contrib_backbone_runs.sbatch`, `contrib_layersweep.sbatch`, `contrib_samelayer.sbatch` (same-layer MaRS through `scripts/main_samelayer.py`; upstream is unchanged).
6. MIDOG: get the data with the [OpenMIBOOD](https://github.com/remic-othr/OpenMIBOOD) scripts and set `MARS_OPENMIBOOD_ROOT`; then `midog_prepare.sbatch`, `midog_run.sbatch`, `midog_contrib_a.sbatch` and `midog_contrib_b.sbatch`.
7. Analysis: `contrib_analysis.sbatch` (residual spectrum, all contribution tables and figures, the PDF; `SKIP_SPECTRUM=1` skips retraining), `midog_analysis.sbatch`, `midog_contrib_analysis.sbatch`, and `samelayer_analysis.py` as in A.

The runs used one RTX 5000 Ada (32 GB). To refresh the archive after new runs: `python scripts/pack_run_outputs.py` (replaces machine paths and host names).

**Final report figures.** Figures 1 and 3 of the final report are drawn by `report/final/fig1_reproduced_vs_published.py` and `report/final/fig3_same_layer.py` (values copied from `results/results.md` and `results/contribution/samelayer.md`); Figure 2 is `results/contribution/fig_label_fix.png`.

**Paths.** Scripts read the data/output location from the `MARS_ASSETS` environment variable (e.g. `export MARS_ASSETS=/path/to/mars-assets`), and Slurm logs go to `logs/` under the directory you submit from (the repo root). Paths in the committed result files are written as `$MARS_ASSETS/...` and `$HOME/...`.

**Commit history.** The history was rewritten on 11 and 12 December 2026 to remove machine-specific paths. Author and commit dates are unchanged, so the pre-registration still precedes the runs it covers. Commit hashes quoted in the documents refer to the original history; [`COMMIT_MAP.txt`](COMMIT_MAP.txt) maps them to the current ones.
