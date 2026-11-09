"""Measure embedding-extraction throughput on a subset, using upstream's own code path.

Builds the dataset exactly like `src/data/dataset.py::_load_clean_medmnist` (size=224,
as_rgb, timm eval transform, batch_size=512, num_workers=0), restricts the train split to
its first N images, and runs `incremental_extract_cls_tokens_norm` into a scratch cache.
Writes a JSON with download time and images/sec so the estimate is read from disk.

Run from the upstream checkout so `src` resolves:
    cd mars && uv run python ../scripts/throughput_check.py --root_path ... --out_json ...
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

MARS_DIR = Path(__file__).resolve().parent.parent / "mars"
sys.path.insert(0, str(MARS_DIR))

import medmnist  # noqa: E402
import torch  # noqa: E402
from medmnist import INFO  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

from src.data.utils import incremental_extract_cls_tokens_norm, load_backbone  # noqa: E402
from src.utils import seed_everything  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root_path", required=True)
    p.add_argument("--scratch_cache", required=True)
    p.add_argument("--out_json", required=True)
    p.add_argument("--dataset", default="chestmnist")
    p.add_argument("--backbone", default="vit_s16")
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--batch_size", type=int, default=512)  # upstream default in get_dataloaders
    p.add_argument("--num_workers", type=int, default=0)  # upstream default (unset)
    p.add_argument("--post_norm_last", action="store_true")
    p.add_argument("--seed", type=int, default=1)  # create_db.py default
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("throughput")
    seed_everything(args.seed)

    backbone, transform = load_backbone(args, training=False)

    data_class = getattr(medmnist, INFO[args.dataset]["python_class"])
    t0 = time.time()
    splits = {}
    for split in ("train", "val", "test"):  # downloads every split, as create_db.py does
        ds = data_class(root=Path(args.root_path) / "medmnist", split=split, size=224,
                        download=True, as_rgb=True, transform=transform)
        ds.labels = ds.labels.reshape(-1,)  # mirror upstream exactly
        splits[split] = ds
    load_s = time.time() - t0
    full_counts = {k: len(v) for k, v in splits.items()}

    subset = Subset(splits["train"], range(min(args.n, len(splits["train"]))))
    loader = DataLoader(subset, batch_size=args.batch_size, num_workers=args.num_workers)

    out = Path(args.scratch_cache)
    out.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.time()
    feats, _ = incremental_extract_cls_tokens_norm(
        backbone, loader, out, split="throughput", logger=logger, post_norm_last=args.post_norm_last
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    extract_s = time.time() - t1

    n = len(subset)
    total = sum(full_counts.values())
    result = {
        "dataset": args.dataset,
        "backbone": args.backbone,
        "n_images": n,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "download_and_load_seconds": load_s,
        "extract_seconds": extract_s,
        "images_per_second": n / extract_s,
        "feature_shape": list(feats.shape),
        "full_split_counts": full_counts,
        "full_total_images": total,
        "extrapolated_full_extract_seconds_per_cache": total / (n / extract_s),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
