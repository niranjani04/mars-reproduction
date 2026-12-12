"""Regenerate every results table in this project from files on disk.

Reads
  <output_root>/<cache>/<backbone>/<train_ds>/<method>/test-*_layer-*_seed-*.json  (+ _manifest.json)
  results/paper_numbers.csv          paper values with table/row provenance
  results/extraction/*.json          per-extraction wall time / size records
Writes
  results/runs.csv                   one row per result JSON
  results/results.csv                aggregated over seeds, joined with the paper
  results/results.md                 markdown version of the above + extraction table

Rows in the expected grid with no result on disk are written as TODO; paper cells with
no transcribed value are written as "not reported". Nothing is estimated.

    uv run python scripts/collect_results.py [--output_root ...] [--expected default]
"""

from __future__ import annotations
import os

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
METRICS = ("AUROC", "AUPR", "FPR95")

# Expected grid for this week (README cache convention). Extend for the full contribution grid.
EXPECTED = {
    "default": [("prenorm", "mars")] + [
        ("postnorm", m) for m in
        ("ae", "mahalanobis", "knn", "vim", "pca_residual", "ocsvm", "msp", "odin")
    ],
    "full": [(c, m) for c in ("prenorm", "postnorm") for m in
             ("mars", "ae", "mahalanobis", "knn", "vim", "pca_residual", "ocsvm", "msp", "odin")],
}
BENCHMARKS = ("chest_cs", "derma_semantic")


def benchmark_of(cfg: dict) -> str:
    tr, te, ex = cfg.get("train_dataset"), cfg.get("test_dataset"), cfg.get("exclude_classes")
    if tr == "chestmnist" and te == "pneumoniamnist" and not ex:
        return "chest_cs"
    if tr == "dermamnist" and te == "dermamnist" and sorted(ex or []) == [4, 5]:
        return "derma_semantic"
    return f"{tr}->{te}" + (f" excl{ex}" if ex else "")


def cache_of(cfg: dict) -> str:
    name = Path(cfg.get("cache_path", "")).name
    return name.replace("embeddings_", "") or "unknown"


def load_runs(output_root: Path) -> list[dict]:
    runs = []
    for res in sorted(output_root.rglob("test-*_seed-*.json")):
        if res.name.endswith("_manifest.json"):
            continue
        if any(part.endswith("_samelayer") for part in res.parts):
            continue  # Experiment 7 runs: summarised by samelayer_analysis.py, not part of these tables
        man = res.with_name(res.name.replace(".json", "_manifest.json"))
        if not man.exists():
            print(f"warning: no manifest for {res}, skipped")
            continue
        manifest = json.loads(man.read_text())
        cfg = manifest["config"]
        payload = json.loads(res.read_text())
        (method_key, metrics), = payload.items()
        runs.append({
            "method": cfg["method"],
            # a non-default --normalize gets its own cache label so it never mixes with the default runs
            "cache": cache_of(cfg) + ("" if cfg.get("normalize") in (None, cfg["method"] in ("ae", "mars"))
                                      else ("_std" if cfg.get("normalize") else "_nostd")),
            "benchmark": benchmark_of(cfg),
            "backbone": cfg["backbone"],
            "layer": cfg["layer"],
            "normalize": cfg.get("normalize"),
            "seed": cfg["seed"],
            **{m: metrics.get(m) for m in METRICS},
            "git_sha": manifest.get("git_sha"),
            "device": manifest.get("device"),
            "result_json": str(res),
        })
    return runs


def load_paper(path: Path) -> dict:
    paper = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            paper[(row["method"], row["benchmark"], row["metric"])] = (float(row["value"]), row["source"])
    return paper


def fmt(mean, std, n):
    if mean is None:
        return "TODO"
    return f"{mean:.2f}" if n < 2 else f"{mean:.2f} ± {std:.2f}"


def aggregate(runs, paper, expected, backbone, layer):
    groups = defaultdict(list)
    for r in runs:
        groups[(r["method"], r["cache"], r["benchmark"], r["backbone"], r["layer"])].append(r)

    keys = [(m, c, b, backbone, layer) for (c, m) in expected for b in BENCHMARKS]
    keys += sorted(k for k in groups if k not in keys)  # anything extra found on disk

    rows = []
    for method, cache, bench, bb, lay in keys:
        g = groups.get((method, cache, bench, bb, lay), [])
        row = {"method": method, "cache": cache, "benchmark": bench, "backbone": bb, "layer": lay,
               "n_seeds": len(g), "seeds": " ".join(str(r["seed"]) for r in sorted(g, key=lambda r: r["seed"]))}
        for m in METRICS:
            vals = [100 * r[m] for r in g if r[m] is not None]
            row[f"{m}_mean"] = statistics.fmean(vals) if vals else None
            row[f"{m}_std"] = statistics.stdev(vals) if len(vals) > 1 else (0.0 if vals else None)
            pv = paper.get((method, bench, m))
            row[f"paper_{m}"] = pv[0] if pv else None
            row[f"paper_{m}_source"] = pv[1] if pv else "not reported"
            row[f"delta_{m}"] = (row[f"{m}_mean"] - pv[0]) if (pv and vals) else None
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def markdown(rows, extraction) -> str:
    def cell(r, m):
        return fmt(r[f"{m}_mean"], r[f"{m}_std"], r["n_seeds"])

    def paper_cell(r, m):
        return f"{r[f'paper_{m}']:.2f}" if r[f"paper_{m}"] is not None else "not reported"

    def delta_cell(r, m):
        if r[f"paper_{m}"] is None:
            return "—"
        if r[f"delta_{m}"] is None:
            return "TODO"
        d = round(r[f"delta_{m}"], 2)
        return "0.00" if d == 0 else f"{d:+.2f}"  # avoid "-0.00" for sub-0.005 differences

    out = ["# Results", "",
           "Generated by `scripts/collect_results.py` from result JSONs on disk. Values in %, "
           "mean ± sample std over seeds. Paper values: arXiv:2606.22649v2 Table 1 "
           "(AUROC only; see `results/paper_numbers.csv` for row/column provenance).", "",
           "| method | cache | benchmark | seeds | AUROC | AUPR | FPR@95 | paper AUROC | Δ AUROC | paper AUPR | paper FPR@95 |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['method']} | {r['cache']} | {r['benchmark']} | {r['n_seeds']} | "
                   f"{cell(r, 'AUROC')} | {cell(r, 'AUPR')} | {cell(r, 'FPR95')} | "
                   f"{paper_cell(r, 'AUROC')} | {delta_cell(r, 'AUROC')} | "
                   f"{paper_cell(r, 'AUPR')} | {paper_cell(r, 'FPR95')} |")

    out += ["", "## Embedding extraction", ""]
    if not extraction:
        out.append("TODO — no extraction records in `results/extraction/` yet.")
    else:
        out += ["| dataset | backbone | cache | exit | wall time | size |", "|---|---|---|---|---|---|"]
        for e in extraction:
            size = f"{e['bytes'] / 2**30:.2f} GiB" if e.get("bytes") else "?"
            mins = f"{e['wall_seconds'] / 60:.1f} min"
            out.append(f"| {e['dataset']} | {e['backbone']} | {e['cache']} | {e['exit_code']} | {mins} | {size} |")
    return "\n".join(out) + "\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output_root", default=os.path.expandvars("$MARS_ASSETS/output"))
    p.add_argument("--results_dir", default=str(REPO / "results"))
    p.add_argument("--expected", default="default", choices=sorted(EXPECTED))
    p.add_argument("--backbone", default="vit_s16")
    p.add_argument("--layer", type=int, default=11)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                   help="seeds aggregated in the main table (paper protocol: three runs); runs.csv keeps all")
    args = p.parse_args()

    results_dir = Path(args.results_dir)
    runs = load_runs(Path(args.output_root))
    paper = load_paper(results_dir / "paper_numbers.csv")
    main_runs = [r for r in runs if r["seed"] in set(args.seeds)]
    rows = aggregate(main_runs, paper, EXPECTED[args.expected], args.backbone, args.layer)
    extraction = sorted(
        (json.loads(f.read_text()) for f in (results_dir / "extraction").glob("*.json")),
        key=lambda e: (e["dataset"], e["cache"]),
    ) if (results_dir / "extraction").is_dir() else []

    write_csv(results_dir / "runs.csv", runs)
    write_csv(results_dir / "results.csv", rows)
    md = markdown(rows, extraction)
    (results_dir / "results.md").write_text(md)
    print(f"{len(runs)} runs -> {results_dir/'results.csv'}, {results_dir/'results.md'}")

    # Refresh the generated blocks of the progress report from the same markdown.
    report = REPO / "report" / "progress_report.md"
    if report.exists():
        results_part, extraction_part = md.split("## Embedding extraction", 1)
        results_body = results_part.split("\n", 2)[2].strip()  # drop the "# Results" heading
        text = report.read_text()
        text = replace_block(text, "results", results_body)
        text = replace_block(text, "extraction", extraction_part.strip())
        report.write_text(text)
        print(f"refreshed generated blocks in {report}")


def replace_block(text: str, name: str, body: str) -> str:
    begin, end = f"<!-- BEGIN generated: {name} -->", f"<!-- END generated: {name} -->"
    if begin not in text or end not in text:
        return text
    head, rest = text.split(begin, 1)
    _, tail = rest.split(end, 1)
    return f"{head}{begin}\n{body}\n{end}{tail}"


if __name__ == "__main__":
    main()
