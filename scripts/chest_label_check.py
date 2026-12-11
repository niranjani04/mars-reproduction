"""Characterise the ChestMNIST labels that upstream caches (finding in DEVIATIONS.md, §6.1).

Checks, all written to results/label_check/chestmnist.json:
  1. mechanism  – cached label[i] == true_labels.reshape(-1)[i] for every i (upstream's reshape)
  2. classes    – values present and the num_classes MSP/ODIN/ViM derive (max + 1)
  3. balance    – fraction of 1s in cached labels vs. the true "any finding" rate
  4. relation   – agreement / phi correlation between cached label and true "any finding" of image i
  5. Maha++     – Mahalanobis distance between the two class means under the shared precision,
                  computed exactly as upstream's Mahalanobis++ does (L2-normalised post-norm layer 11),
                  for the cached labels and for the true "any finding" labels.

    cd mars && uv run python ../scripts/chest_label_check.py
"""

from __future__ import annotations
import os

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.covariance import EmpiricalCovariance

REPO = Path(__file__).resolve().parent.parent


def l2n(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-10)  # as upstream distance.py


def maha_between_means(feats: np.ndarray, labels: np.ndarray) -> dict:
    feats = l2n(feats)
    classes = np.unique(labels)
    means, centered = [], []
    for c in classes:
        f = feats[labels == c]
        m = f.mean(axis=0)
        means.append(m)
        centered.append(f - m)
    ec = EmpiricalCovariance(assume_centered=True).fit(np.concatenate(centered).astype(np.float64))
    d = means[1] - means[0]
    return {
        "classes": classes.tolist(),
        "class_counts": [int((labels == c).sum()) for c in classes],
        "euclidean_between_means": float(np.linalg.norm(d)),
        "mahalanobis_between_means": float(np.sqrt(d @ ec.precision_ @ d)),
    }


def phi(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a.astype(float), b.astype(float))[0, 1])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--assets", default=os.path.expandvars("$MARS_ASSETS"))
    p.add_argument("--backbone", default="vit_s16")
    p.add_argument("--layer", type=int, default=11)
    p.add_argument("--out", default=str(REPO / "results" / "label_check" / "chestmnist.json"))
    args = p.parse_args()

    assets = Path(args.assets)
    npz = np.load(assets / "data" / "medmnist" / "chestmnist_224.npz")  # lazy per key; images not loaded
    out = {"source_npz": str(assets / "data/medmnist/chestmnist_224.npz")}

    for cache in ("prenorm", "postnorm"):
        root = assets / f"embeddings_{cache}" / "chestmnist" / args.backbone
        for split in ("train", "val", "test"):
            true = npz[f"{split}_labels"]                       # [N, 14]
            cached = np.load(root / f"{split}_labels.npy")      # [N]
            n = true.shape[0]
            any_finding = (true.sum(axis=1) > 0).astype(int)
            key = f"{cache}/{split}"
            out[key] = {
                "n": int(n),
                "true_label_shape": list(true.shape),
                "cached_equals_flattened_prefix": bool(np.array_equal(cached, true.reshape(-1)[:n])),
                "cached_values": np.unique(cached).tolist(),
                "num_classes_derived_by_upstream": int(cached.max()) + 1,
                "cached_fraction_ones": float(cached.mean()),
                "true_any_finding_rate": float(any_finding.mean()),
                "agreement_cached_vs_any_finding": float((cached == any_finding).mean()),
                "phi_cached_vs_any_finding": phi(cached, any_finding),
            }

    # Mahalanobis++ geometry on the post-norm cache it is run on
    root = assets / "embeddings_postnorm" / "chestmnist" / args.backbone
    feats = np.load(root / "train_embeddings.npy", mmap_mode="r")[:, args.layer, :].astype(np.float32)
    cached = np.load(root / "train_labels.npy")
    any_finding = (npz["train_labels"].sum(axis=1) > 0).astype(int)
    out["mahalanobis_pp_train_postnorm"] = {
        "layer": args.layer,
        "cached_labels": maha_between_means(feats, cached),
        "true_any_finding_labels": maha_between_means(feats, any_finding),
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
