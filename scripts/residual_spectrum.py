"""Experiment 3 (PREREGISTRATION.md): the paper's residual-space analysis (§3.2, Fig. 2) on chest and derma.

For each (benchmark, cache, seed) it loads the trained MaRS autoencoder checkpoint written by main.py
(it does not retrain when the checkpoint exists), recomputes the residuals r = x_hat - x exactly as
upstream does (same data loading, class exclusion and --normalize), and reports:
  - eigenvalues of the ID-train residual covariance (+1e-6 I, as MaRS), and how many PCs hold 90% of variance
  - per-PC mean squared deviation E[(u_i^T r)^2] for ID test and OOD, and rho_i = E_OOD / E_ID
  - mean rho over the high-variance PCs (first 90% of variance) and over the remaining low-variance PCs,
    and their ratio (the paper reports 1.64x on MIDOG+FNAC2019)
  - AUROC of the Mahalanobis score restricted to each subspace, of full MaRS, and of the L2 norm
Writes results/residual_spectrum/<bench>_<cache>_s<seed>.npz/.json and summary.json.

    cd mars && uv run python ../scripts/residual_spectrum.py --assets $MARS_ASSETS [--caches prenorm postnorm]
"""

from __future__ import annotations
import os

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "mars"))

from main import build_parser, build_ood_config, resolve_normalize  # noqa: E402
from src.constants import NUM_LAYERS  # noqa: E402
from src.data.utils import _load_embedding_midog, _load_embedding_splits, compute_normalization, exclude_classes  # noqa: E402
from src.ood_detectors import OODEmbeddingData, build_detector  # noqa: E402
from src.utils import seed_everything  # noqa: E402

BENCH = {
    "chest_cs": ["--train_dataset", "chestmnist", "--test_dataset", "pneumoniamnist"],
    "derma_semantic": ["--train_dataset", "dermamnist", "--test_dataset", "dermamnist", "--exclude_classes", "4", "5"],
    # added 11 Dec: the paper's own Fig. 2 setting (MIDOG ID, FNAC2019 OOD); not in the default list
    "midog_fnac2019": ["--train_dataset", "midog", "--test_dataset", "midog", "--midog_test_split", "test_midog_fnac2019"],
}
DEFAULT_BENCH = ["chest_cs", "derma_semantic"]


def auroc(id_score: np.ndarray, ood_score: np.ndarray) -> float:
    """Higher score = more OOD (distance-like); AUROC with ID as the positive class, as upstream."""
    y = np.r_[np.ones(len(id_score)), np.zeros(len(ood_score))]
    return float(roc_auc_score(y, -np.r_[id_score, ood_score]))


def residuals(bench: str, cache: str, seed: int, assets: Path, backbone: str, logger) -> tuple:
    argv = ["--cache_path", str(assets / f"embeddings_{cache}"), "--output_path", str(assets / "output" / cache),
            "--backbone", backbone, "--method", "mars", "--seed", str(seed), "--layer", "-1", *BENCH[bench]]
    args = build_parser().parse_args(argv)
    args.normalize = resolve_normalize(args)
    seed_everything(seed=args.seed)
    args.layer = NUM_LAYERS[args.backbone.split("_")[1][0]] - 1
    if args.train_dataset == "midog":
        tr, va, te, ood = _load_embedding_midog(args, args.midog_test_split)
    else:
        tr, va, te, ood = _load_embedding_splits(args)
    if args.exclude_classes:
        tr, va, te, ood = exclude_classes(tr, va, te, ood, args.exclude_classes)
    if args.normalize:
        mu, sigma = compute_normalization(tr)
        for s in (tr, va, te, ood):
            s["embeddings"] = (s["embeddings"] - mu) / sigma
    det = build_detector("mars", build_ood_config(args), logger, OODEmbeddingData(tr, va, te, ood))
    run_id = f"mars_{args.projection_loss}_{args.optimizer}_{args.lr}_e{args.num_epochs}_s{args.seed}"
    expected = (Path(args.output_path) / args.backbone / args.train_dataset / "mars" / run_id / "ckpts"
                / f"projection_layer{args.layer}_seed{args.seed}.pt")
    ckpt_existed = expected.exists()   # False means the AE is trained here (and saved where main.py would)
    trainer, train_l, _, test_l, ood_l, _ = det._prepare_projection()
    _, r_tr = trainer.evaluate(train_l, best=True, return_residual=True)
    _, r_id = trainer.evaluate(test_l, best=True, return_residual=True)
    _, r_ood = trainer.evaluate(ood_l, best=True, return_residual=True)
    return r_tr, r_id, r_ood, str(trainer.ckpt_path), ckpt_existed


def analyse(r_tr, r_id, r_ood) -> tuple[dict, dict]:
    cov = np.cov(r_tr, rowvar=False) + 1e-6 * np.eye(r_tr.shape[1])
    lam, U = np.linalg.eigh(cov)
    order = np.argsort(lam)[::-1]
    lam, U = lam[order], U[:, order]
    cum = np.cumsum(lam) / lam.sum()
    k90 = int(np.searchsorted(cum, 0.90) + 1)            # number of PCs holding 90% of the variance
    p_id, p_ood = (r_id @ U) ** 2, (r_ood @ U) ** 2      # [n, D] squared projections
    e_id, e_ood = p_id.mean(0), p_ood.mean(0)
    rho = e_ood / e_id
    hi, lo = slice(0, k90), slice(k90, None)
    s_id, s_ood = p_id / lam, p_ood / lam                 # per-PC Mahalanobis terms
    out = {
        "dim": int(len(lam)),
        "k90": k90,
        "k90_fraction": k90 / len(lam),
        "anisotropic_lt_one_third": bool(k90 < len(lam) / 3),
        "rho_mean_high": float(rho[hi].mean()),
        "rho_mean_low": float(rho[lo].mean()),
        "rho_ratio_low_over_high": float(rho[lo].mean() / rho[hi].mean()),
        "auroc_mars_full": auroc(s_id.sum(1), s_ood.sum(1)),
        "auroc_mars_high_subspace": auroc(s_id[:, hi].sum(1), s_ood[:, hi].sum(1)),
        "auroc_mars_low_subspace": auroc(s_id[:, lo].sum(1), s_ood[:, lo].sum(1)),
        "auroc_l2": auroc(np.linalg.norm(r_id, axis=1), np.linalg.norm(r_ood, axis=1)),
        "n_train": int(len(r_tr)), "n_id_test": int(len(r_id)), "n_ood": int(len(r_ood)),
    }
    arrays = {"eigenvalues": lam, "cumvar": cum, "msd_id": e_id, "msd_ood": e_ood, "rho": rho}
    return out, arrays


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--assets", default=os.path.expandvars("$MARS_ASSETS"))
    p.add_argument("--backbone", default="vit_s16")
    p.add_argument("--caches", nargs="+", default=["prenorm", "postnorm"])
    p.add_argument("--benchmarks", nargs="+", default=DEFAULT_BENCH)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--out_dir", default=str(REPO / "results" / "residual_spectrum"))
    args = p.parse_args()

    logging.basicConfig(level=logging.WARNING)
    logger = logging.getLogger("spectrum")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for bench in args.benchmarks:
        for cache in args.caches:
            for seed in args.seeds:
                r_tr, r_id, r_ood, ckpt, existed = residuals(bench, cache, seed, Path(args.assets), args.backbone, logger)
                stats, arrays = analyse(r_tr, r_id, r_ood)
                row = {"benchmark": bench, "cache": cache, "seed": seed, "backbone": args.backbone,
                       "ckpt": ckpt, "ckpt_reused": existed, **stats}
                stem = f"{bench}_{cache}_{args.backbone}_s{seed}"
                np.savez(out_dir / f"{stem}.npz", **arrays)
                (out_dir / f"{stem}.json").write_text(json.dumps(row, indent=2))
                summary.append(row)
                print(f"{stem}: k90={stats['k90']}/{stats['dim']} rho_low/high={stats['rho_ratio_low_over_high']:.2f} "
                      f"AUROC full={stats['auroc_mars_full']:.4f} hi={stats['auroc_mars_high_subspace']:.4f} "
                      f"lo={stats['auroc_mars_low_subspace']:.4f} l2={stats['auroc_l2']:.4f}", flush=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
