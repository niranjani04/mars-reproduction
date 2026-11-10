"""Compare two upstream result JSONs leaf by leaf (numbers only) and write a report.

Usage: python compare_results_json.py --reference A.json --candidate B.json --out report.json [--meta k=v ...]
"""
import argparse
import json
import math


def flatten(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}{k}."))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}{i}."))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix.rstrip(".")] = float(obj)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta", nargs="*", default=[])
    a = ap.parse_args()

    ref = flatten(json.load(open(a.reference)))
    cand = flatten(json.load(open(a.candidate)))
    keys = sorted(set(ref) | set(cand))
    rows = []
    for k in keys:
        r, c = ref.get(k), cand.get(k)
        diff = None if r is None or c is None or math.isnan(r) or math.isnan(c) else c - r
        rows.append({"key": k, "reference": r, "candidate": c, "diff": diff, "identical": r == c})
    diffs = [abs(x["diff"]) for x in rows if x["diff"] is not None]
    report = {
        "reference": a.reference,
        "candidate": a.candidate,
        "meta": dict(m.split("=", 1) for m in a.meta),
        "n_numeric_fields": len(rows),
        "n_identical": sum(x["identical"] for x in rows),
        "only_in_reference": [k for k in keys if k not in cand],
        "only_in_candidate": [k for k in keys if k not in ref],
        "max_abs_diff": max(diffs) if diffs else None,
        "fields": rows,
    }
    with open(a.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"fields={report['n_numeric_fields']} identical={report['n_identical']} "
          f"max_abs_diff={report['max_abs_diff']}")
    for x in rows:
        print(f"  {x['key']}: reference={x['reference']} candidate={x['candidate']} diff={x['diff']}")


if __name__ == "__main__":
    main()
