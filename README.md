# Reproducing MaRS, plus four checks of the comparison

Course project, *Deep Learning in Biomedicine and Personalized Medicine* (MBZUAI, Fall 2026).

We reproduce **MaRS** (Di Salvo, Doerrich, Ledig, *MaRS: Robust OOD Detection via Mahalanobis Residual Scoring*, MICCAI 2026, [arXiv:2606.22649](https://arxiv.org/abs/2606.22649); code [francescodisalvo05/mars](https://github.com/francescodisalvo05/mars), Apache-2.0). Then we test whether its comparison with the baselines is fair. MaRS feeds frozen ViT features into a small autoencoder and scores the reconstruction residual with a Mahalanobis distance.

**Full write-up:** [`report/mars_reproduction_report.pdf`](report/mars_reproduction_report.pdf) (19 pages). Every number in it is read from the result files in `results/`.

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
| `report/` | Report builder (`build_full_report.py`) and the PDF |
| `mars/` | Upstream clone (not vendored; commit pinned in `DEVIATIONS.md`) |

## Reproducing

1. Clone upstream MaRS into `mars/` at the commit in `DEVIATIONS.md` and set up its environment with `uv`.
2. Run the sbatch stages in the order given in Appendix A of the report.
   - The runs used one RTX 5000 Ada (32 GB) on a Slurm cluster.
   - MIDOG data comes from the [OpenMIBOOD](https://github.com/remic-othr/OpenMIBOOD) download scripts; set `MARS_OPENMIBOOD_ROOT` to point at it.
3. `contrib_analysis.sbatch` rebuilds every table and the PDF from the result files.

**Paths.** Scripts read the data/output location from the `MARS_ASSETS` environment variable (e.g. `export MARS_ASSETS=/path/to/mars-assets`), and Slurm logs go to `logs/` under the directory you submit from (the repo root). Paths in the committed result files are written as `$MARS_ASSETS/...` and `$HOME/...`.

**Commit history.** The history was rewritten on 11 December 2026 to remove machine-specific paths. Author and commit dates are unchanged, so the pre-registration still precedes the runs it covers. Commit hashes quoted in the documents refer to the original history; [`COMMIT_MAP.txt`](COMMIT_MAP.txt) maps them to the current ones.
