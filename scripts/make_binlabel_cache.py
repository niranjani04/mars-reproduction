"""Build the label-fix caches for Experiment 1 (PREREGISTRATION.md).

For each source cache (prenorm, postnorm) this creates embeddings_<cache>_binlabel/ with
  chestmnist/<backbone>/{split}_embeddings.npy  -> symlink to the original file (unchanged features)
  chestmnist/<backbone>/{split}_labels.npy      -> NEW: int32 [N], 1 = any of the 14 findings, 0 = no finding
  pneumoniamnist/<backbone>                      -> symlink to the original directory (OOD set unchanged)
Upstream code is not modified: main.py reads these files exactly as it reads the originals.

Checks before writing (any failure aborts):
  - the cached labels equal upstream's flattened prefix (same image order as the npz)
  - the cached embedding row count equals the npz label row count

    cd mars && uv run python ../scripts/make_binlabel_cache.py
"""

from __future__ import annotations
import os

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--assets", default=os.path.expandvars("$MARS_ASSETS"))
    p.add_argument("--backbone", default="vit_s16")
    p.add_argument("--caches", nargs="+", default=["prenorm", "postnorm"])
    p.add_argument("--out", default=str(REPO / "results" / "label_fix" / "binlabel_cache.json"))
    args = p.parse_args()

    assets = Path(args.assets)
    npz = np.load(assets / "data" / "medmnist" / "chestmnist_224.npz")
    record = {"rule": "label = 1 if any of the 14 ChestMNIST findings is present else 0", "caches": {}}

    for cache in args.caches:
        src_root = assets / f"embeddings_{cache}"
        dst_root = assets / f"embeddings_{cache}_binlabel"
        src = src_root / "chestmnist" / args.backbone
        dst = dst_root / "chestmnist" / args.backbone
        dst.mkdir(parents=True, exist_ok=True)
        rec = {}
        for split in ("train", "val", "test"):
            true = npz[f"{split}_labels"]                        # [N, 14]
            n = true.shape[0]
            old = np.load(src / f"{split}_labels.npy")
            emb = np.load(src / f"{split}_embeddings.npy", mmap_mode="r")
            assert emb.shape[0] == n, f"{cache}/{split}: {emb.shape[0]} embeddings vs {n} labels"
            assert np.array_equal(old, true.reshape(-1)[:n]), f"{cache}/{split}: image order differs from npz"
            new = (true.sum(axis=1) > 0).astype(np.int32)
            np.save(dst / f"{split}_labels.npy", new)
            link = dst / f"{split}_embeddings.npy"
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(src / f"{split}_embeddings.npy")
            rec[split] = {"n": int(n), "fraction_any_finding": float(new.mean()),
                          "old_fraction_ones": float(old.mean())}
        ood = dst_root / "pneumoniamnist" / args.backbone
        ood.parent.mkdir(parents=True, exist_ok=True)
        if not ood.exists():
            ood.symlink_to(src_root / "pneumoniamnist" / args.backbone, target_is_directory=True)
        record["caches"][cache] = {"path": str(dst_root), **rec}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
