"""Download the 224x224 MedMNIST splits used by the reproduction and record time/size to JSON.

Uses the same call as upstream `src/data/dataset.py::_load_clean_medmnist`
(root=<root_path>/medmnist, size=224, download=True).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import medmnist
from medmnist import INFO


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root_path", required=True)
    p.add_argument("--out_json", required=True)
    p.add_argument("--datasets", nargs="+", default=["chestmnist", "pneumoniamnist", "dermamnist"])
    args = p.parse_args()

    root = Path(args.root_path) / "medmnist"
    root.mkdir(parents=True, exist_ok=True)  # medmnist refuses a missing root; upstream never creates it

    records = []
    for name in args.datasets:
        cls = getattr(medmnist, INFO[name]["python_class"])
        t0 = time.time()
        counts = {split: len(cls(root=str(root), split=split, size=224, download=True))
                  for split in ("train", "val", "test")}
        npz = root / f"{name}_224.npz"
        records.append({
            "dataset": name,
            "seconds": time.time() - t0,
            "npz_bytes": npz.stat().st_size,
            "split_counts": counts,
        })
        print(json.dumps(records[-1]), flush=True)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
