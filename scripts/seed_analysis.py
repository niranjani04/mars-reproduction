"""Where does the paper's reported value fall among achievable 3-seed means?

The paper reports the mean AUROC of three runs (arXiv:2606.22649v2 p.5 and Table 1 caption)
without seeds or std. With K seeds on disk, every 3-seed subset gives one achievable "paper-style"
mean; this script reports that distribution and the paper value's position in it.

    uv run python scripts/seed_analysis.py --methods mars ae --benchmark derma_semantic
"""

from __future__ import annotations
import os

import argparse
import csv
import itertools
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_results import load_paper, load_runs  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output_root", default=os.path.expandvars("$MARS_ASSETS/output"))
    p.add_argument("--methods", nargs="+", default=["mars", "ae"])
    p.add_argument("--benchmark", default="derma_semantic")
    p.add_argument("--layer", type=int, default=11)
    p.add_argument("--subset_size", type=int, default=3)
    p.add_argument("--out_dir", default=str(REPO / "results" / "seed_analysis"))
    args = p.parse_args()

    runs = load_runs(Path(args.output_root))
    paper = load_paper(REPO / "results" / "paper_numbers.csv")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report, md = {}, ["# Seed analysis", "",
                      f"Benchmark `{args.benchmark}`, layer {args.layer}. Paper value = mean of "
                      f"{args.subset_size} runs (seeds unknown). AUROC in %.", "",
                      "| method | cache | seeds | per-seed mean ± std | min–max seed | "
                      f"#{args.subset_size}-seed subsets | subset-mean min–max | paper | "
                      "subsets with mean ≥ paper | paper percentile |",
                      "|---|---|---|---|---|---|---|---|---|---|"]
    for method in args.methods:
        rs = sorted((r for r in runs if r["method"] == method and r["benchmark"] == args.benchmark
                     and r["layer"] == args.layer), key=lambda r: r["seed"])
        if not rs:
            md.append(f"| {method} | — | 0 | TODO | | | | | | |")
            continue
        caches = sorted({r["cache"] for r in rs})
        vals = [100 * r["AUROC"] for r in rs]
        seeds = [r["seed"] for r in rs]
        subs = [statistics.fmean(c) for c in itertools.combinations(vals, args.subset_size)]
        pv = paper.get((method, args.benchmark, "AUROC"))
        pval = pv[0] if pv else None
        n_ge = sum(s >= pval for s in subs) if pval is not None else None
        pct = 100 * sum(s < pval for s in subs) / len(subs) if pval is not None else None
        report[method] = {
            "cache": caches, "seeds": seeds, "auroc_per_seed": vals,
            "mean": statistics.fmean(vals), "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            "n_subsets": len(subs), "subset_mean_min": min(subs), "subset_mean_max": max(subs),
            "paper": pval, "paper_source": pv[1] if pv else "not reported",
            "n_subsets_ge_paper": n_ge, "paper_percentile_among_subset_means": pct,
        }
        r = report[method]
        md.append(f"| {method} | {'/'.join(caches)} | {len(seeds)} | {r['mean']:.2f} ± {r['std']:.2f} | "
                  f"{min(vals):.2f}–{max(vals):.2f} | {len(subs)} | {r['subset_mean_min']:.2f}–"
                  f"{r['subset_mean_max']:.2f} | {pval if pval is not None else 'not reported'} | "
                  f"{n_ge}/{len(subs)} | {pct:.1f} |")
        with (out_dir / f"{method}_{args.benchmark}_per_seed.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["seed", "AUROC"])
            w.writerows(zip(seeds, vals))

    (out_dir / f"{args.benchmark}.json").write_text(json.dumps(report, indent=2))
    (out_dir / f"{args.benchmark}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
