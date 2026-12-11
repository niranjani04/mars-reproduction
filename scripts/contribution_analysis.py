"""Evaluate the pre-registered contribution experiments (PREREGISTRATION.md) from result files on disk.

Reads every result JSON + manifest under <output_root> (via collect_results.load_runs), the per-run logs
(validation accuracy of MSP/ODIN/ViM), results/label_fix/binlabel_cache.json and
results/residual_spectrum/summary.json. Writes results/contribution/{summary.md, summary.json, *.csv}
and, if matplotlib is importable, results/contribution/fig_*.png.

Every verdict uses the decision rule written in PREREGISTRATION.md; nothing is typed by hand.

    cd mars && uv run --with matplotlib python ../scripts/contribution_analysis.py
"""

from __future__ import annotations
import os

import argparse
import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from collect_results import load_runs  # noqa: E402

S3, S10 = [0, 1, 2], list(range(10))
BENCHES = ("chest_cs", "derma_semantic")
BNAME = {"chest_cs": "Chest X-ray (covariate)", "derma_semantic": "Dermatoscopy (semantic)"}
MNAME = {"mars": "MaRS", "ae": "AE", "mahalanobis": "Mahalanobis++", "pca_residual": "Residual (PCA)",
         "knn": "Deep kNN", "ocsvm": "OCSVM", "msp": "MSP", "odin": "ODIN", "vim": "ViM"}
PAPER = {}  # (method, bench) -> AUROC, filled from results/paper_numbers.csv


def mean_sd(v):
    if not v:
        return None, None
    return st.fmean(v), (st.stdev(v) if len(v) > 1 else 0.0)


def fmt(v, nd=2):
    m, s = mean_sd(v)
    if m is None:
        return "not run"
    return f"{m:.{nd}f}" if len(v) == 1 else f"{m:.{nd}f} ± {s:.{nd}f}"


def fp(p):
    return "—" if p is None or (isinstance(p, float) and np.isnan(p)) else (f"{p:.2g}" if p < 0.001 else f"{p:.3f}")


class Runs:
    def __init__(self, runs):
        self.idx = {}    # last layer (11): every experiment except the layer sweep
        self.lidx = {}   # every layer, for Experiment 6
        for r in runs:
            k = (r["method"], r["cache"], r["benchmark"], r["backbone"])
            self.lidx.setdefault(k + (int(r["layer"]),), {})[r["seed"]] = r
            if int(r["layer"]) == 11:
                self.idx.setdefault(k, {})[r["seed"]] = r

    def at_layer(self, method, cache, bench, layer, backbone="vit_s16", seeds=None):
        d = self.lidx.get((method, cache, bench, backbone, layer), {})
        return [100 * d[s]["AUROC"] for s in sorted(d) if seeds is None or s in seeds]

    def auroc(self, method, cache, bench, backbone="vit_s16", seeds=None):
        d = self.idx.get((method, cache, bench, backbone), {})
        return [100 * d[s]["AUROC"] for s in sorted(d) if seeds is None or s in seeds]

    def one(self, method, cache, bench, backbone="vit_s16"):
        """Deterministic method: its value (seed 0 if present, else any seed)."""
        d = self.idx.get((method, cache, bench, backbone), {})
        if not d:
            return None
        return 100 * d[0 if 0 in d else sorted(d)[0]]["AUROC"]


def flip(method, cache):
    return cache + ("_nostd" if method in ("mars", "ae") else "_std")


def val_acc(logs: Path, cache, method, bench, seed, backbone="vit_s16"):
    for name in (f"{cache}_{backbone}_{method}_{bench}_L-1_s{seed}.log", f"{cache}_{method}_{bench}_L-1_s{seed}.log"):
        f = logs / name
        if f.exists():
            m = re.search(r"Validation accuracy: ([\d.]+)%", f.read_text())
            if m:
                return float(m.group(1))
    return None


# ---------------------------------------------------------------- Experiment 1
def label_fix(R: Runs, logs: Path, res_dir: Path):
    out, lines, rows = {}, [], []
    mars10 = R.auroc("mars", "prenorm", "chest_cs", seeds=S10)
    out["mars_seeds"] = mars10
    bl = json.loads((res_dir / "label_fix" / "binlabel_cache.json").read_text()) \
        if (res_dir / "label_fix" / "binlabel_cache.json").exists() else None
    maj_fixed = 100 * (1 - bl["caches"]["postnorm"]["val"]["fraction_any_finding"]) if bl else None

    lines += ["## Experiment 1 (primary): label fix on chest X-ray", "",
              "AUROC %, mean ± sample std over seeds. Baselines on the post-norm cache, MaRS on pre-norm "
              "(the paper's protocol). *Original* = upstream's corrupted labels; *fixed* = binary "
              "\"any finding\" label. Seeds 0–2 is the paper's 3-run protocol.", "",
              "| method | labels | seeds 0–2 | seeds 0–9 | min–max (0–9) | val. accuracy | paper |",
              "|---|---|---|---|---|---|---|"]
    m3 = R.auroc("mars", "prenorm", "chest_cs", seeds=S3)
    lines.append(f"| MaRS | (label-free) | {fmt(m3)} | {fmt(mars10)} | "
                 f"{min(mars10):.2f}–{max(mars10):.2f} | — | {PAPER.get(('mars','chest_cs'),'')} |" if mars10 else
                 "| MaRS | (label-free) | not run | not run | | | |")
    per = {}
    for m in ("msp", "odin", "vim", "mahalanobis"):
        for lab, cache in (("original", "postnorm"), ("fixed", "postnorm_binlabel")):
            v3, v10 = R.auroc(m, cache, "chest_cs", seeds=S3), R.auroc(m, cache, "chest_cs", seeds=S10)
            if m == "mahalanobis":
                one = R.one(m, cache, "chest_cs")
                v3 = v10 = [one] if one is not None else []
            accs = [a for a in (val_acc(logs, cache, m, "chest_cs", s) for s in S10) if a is not None]
            per[(m, lab)] = {"s3": v3, "s10": v10, "val_acc": accs}
            mm = f"{min(v10):.2f}–{max(v10):.2f}" if len(v10) > 1 else "deterministic"
            acc = fmt(accs) if accs else "—"
            lines.append(f"| {MNAME[m]} | {lab} | {fmt(v3)} | {fmt(v10)} | {mm} | {acc} | "
                         f"{PAPER.get((m,'chest_cs'),'') if lab == 'original' else ''} |")
            rows.append({"method": m, "labels": lab, "seeds_0_2": v3, "seeds_0_9": v10, "val_acc": accs})
    if maj_fixed is not None:
        lines += ["", f"Majority-class validation accuracy: 95.15% with the original labels (always class 0), "
                      f"{maj_fixed:.2f}% with the fixed labels."]

    # H1
    sd = {m: mean_sd(per[(m, "fixed")]["s10"])[1] for m in ("msp", "vim")}
    sd_o = {m: mean_sd(per[(m, "original")]["s10"])[1] for m in ("msp", "vim")}
    if None in sd.values():
        h1 = "not run"
    elif all(v < 2.0 for v in sd.values()):
        h1 = "SUPPORTED"
    elif any(v > 5.0 for v in sd.values()):
        h1 = "REFUTED"
    else:
        h1 = "PARTIALLY SUPPORTED"
    out["H1"] = {"verdict": h1, "std_fixed": sd, "std_original": sd_o}

    # H2
    tests, cls = {}, {}
    for m in ("msp", "odin", "vim", "mahalanobis"):
        v = per[(m, "fixed")]["s10"]
        if not v or len(mars10) < 2:
            continue
        diff = st.fmean(v) - st.fmean(mars10)
        if m == "mahalanobis":
            p = float(stats.ttest_1samp(mars10, v[0]).pvalue)
            test = "one-sample t (MaRS seeds vs deterministic value)"
        else:
            p = float(stats.ttest_ind(v, mars10, equal_var=False).pvalue)
            test = "Welch t"
        c = "not significantly different" if p >= 0.05 else ("significantly ABOVE MaRS" if diff > 0 else "significantly below MaRS")
        tests[m] = {"diff_vs_mars": diff, "p": p, "test": test, "class": c}
        cls[m] = c
    if len(cls) < 4:
        h2 = "not run (incomplete)"
    elif any("ABOVE" in c for c in cls.values()):
        h2 = "OUTCOME B — the paper's chest ranking changes with real labels"
    elif any("not significantly" in c for c in cls.values()):
        h2 = "OUTCOME C — inconclusive: MaRS is not distinguishable from at least one fixed-label method"
    else:
        h2 = "OUTCOME A — the paper's chest ranking holds with real labels"
    out["H2"] = {"verdict": h2, "tests": tests}

    # H3
    mo, mf = per[("mahalanobis", "original")]["s10"], per[("mahalanobis", "fixed")]["s10"]
    if mo and mf:
        d = mf[0] - mo[0]
        h3 = f"{'SUPPORTED' if abs(d) < 1 else 'REFUTED'} (change {d:+.2f} points)"
    else:
        d, h3 = None, "not run"
    out["H3"] = {"verdict": h3, "change": d}

    # H4
    h4 = {}
    for lab, cache in (("original", "postnorm"), ("fixed", "postnorm_binlabel")):
        a = dict(zip(sorted(R.idx.get(("msp", cache, "chest_cs", "vit_s16"), {})), R.auroc("msp", cache, "chest_cs")))
        b = dict(zip(sorted(R.idx.get(("odin", cache, "chest_cs", "vit_s16"), {})), R.auroc("odin", cache, "chest_cs")))
        common = sorted(set(a) & set(b))
        if common:
            mx = max(abs(a[s] - b[s]) for s in common)
            h4[lab] = {"max_abs_diff": mx, "n": len(common)}
    v4 = h4.get("fixed")
    out["H4"] = {"verdict": ("not run" if not v4 else f"{'SUPPORTED' if v4['max_abs_diff'] < 0.5 else 'REFUTED'} "
                              f"(max per-seed |ODIN − MSP| = {v4['max_abs_diff']:.4f} points)"), **h4}

    # Mahalanobis++ fixed labels under other settings (used in Experiment 2)
    extra = {c: R.one("mahalanobis", c, "chest_cs") for c in
             ("prenorm_binlabel", "postnorm_binlabel", "prenorm_binlabel_std", "postnorm_binlabel_std")}
    out["maha_fixed_settings"] = extra

    lines += ["", "**Pre-registered hypotheses**", "",
              f"- **H1 (seed variance collapses with real labels):** {h1}. 10-seed std, fixed labels: "
              + ", ".join(f"{MNAME[m]} {v:.2f}" for m, v in sd.items() if v is not None)
              + "; original labels: " + ", ".join(f"{MNAME[m]} {v:.2f}" for m, v in sd_o.items() if v is not None) + ".",
              f"- **H2 (validity of the paper's chest comparison):** {h2}."]
    for m, t in tests.items():
        lines.append(f"  - {MNAME[m]} (fixed) − MaRS = {t['diff_vs_mars']:+.2f} points, p = {fp(t['p'])} "
                     f"({t['test']}): {t['class']}.")
    lines += [f"- **H3 (Mahalanobis++ changes < 1 point):** {h3}.",
              f"- **H4 (ODIN ≡ MSP persists with two real classes):** {out['H4']['verdict']}."
              + (f" With the original labels: {h4['original']['max_abs_diff']:.4f}." if "original" in h4 else ""), ""]
    return out, lines, rows


# ---------------------------------------------------------------- Experiment 2
AUDIT = ("mars", "ae", "mahalanobis", "pca_residual", "knn")
SETTINGS = (("prenorm", False), ("prenorm", True), ("postnorm", False), ("postnorm", True))


def setting_label(method, cache, flipped):
    std_default = method in ("mars", "ae")
    std = (not std_default) if flipped else std_default
    return f"{cache}, {'std on' if std else 'std off'}{' (default)' if not flipped else ''}"


def norm_audit(R: Runs, main_rows):
    out, lines = {}, ["## Experiment 2: normalisation fairness audit", "",
                      "AUROC %, seeds 0–2 for MaRS/AE, deterministic methods once. *std* = upstream's per-dimension "
                      "standardisation (`--normalize`); *(default)* marks upstream's default for that method. "
                      "**Bold** = the paper's protocol (MaRS pre-norm, baselines post-norm, default std).", ""]
    grid = {}
    for b in BENCHES:
        lines += [f"### {BNAME[b]}", "", "| method | " + " | ".join(
            f"{c} / {'flipped std' if f else 'default std'}" for c, f in SETTINGS) + " |", "|---" * 5 + "|"]
        methods = list(AUDIT) + (["mahalanobis_fixed"] if b == "chest_cs" else [])
        for m in methods:
            cells = []
            for c, f in SETTINGS:
                if m == "mahalanobis_fixed":
                    cc = f"{c}_binlabel" + ("_std" if f else "")
                    v = R.auroc("mahalanobis", cc, b, seeds=[0])
                else:
                    cc = flip(m, c) if f else c
                    v = R.auroc(m, cc, b, seeds=S3)
                grid[(m, b, c, f)] = v
                txt = fmt(v)
                paper_proto = (not f) and ((m == "mars" and c == "prenorm") or (m != "mars" and c == "postnorm"))
                cells.append(f"**{txt}**" if paper_proto and v else txt)
            name = "Mahalanobis++ (fixed labels)" if m == "mahalanobis_fixed" else MNAME[m]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")

    def mean_of(m, b, c, f):
        v = grid.get((m, b, c, f))
        return st.fmean(v) if v else None

    # H5: Fig. 3 right, averaged over the two benchmarks, default std
    h5, ok = {}, True
    for m, want in (("pca_residual", +1), ("mahalanobis", +1), ("mars", -1)):
        pre = [mean_of(m, b, "prenorm", False) for b in BENCHES]
        post = [mean_of(m, b, "postnorm", False) for b in BENCHES]
        if None in pre + post:
            ok = None
            continue
        d = st.fmean(post) - st.fmean(pre)
        h5[m] = {"pre": st.fmean(pre), "post": st.fmean(post), "post_minus_pre": d, "matches_paper": (d > 0) == (want > 0)}
        ok = ok and h5[m]["matches_paper"]
    v5 = "not run" if ok is None else ("REPLICATED" if ok else "NOT REPLICATED")
    out["H5"] = {"verdict": v5, **h5}
    lines += ["**H5 (paper Fig. 3 right: post-norm helps Residual and Mahalanobis++, hurts MaRS; mean over the 2 "
              f"benchmarks, default std):** {v5}.", ""]
    for m, d in h5.items():
        lines.append(f"- {MNAME[m]}: pre-norm {d['pre']:.2f}, post-norm {d['post']:.2f} "
                     f"(post − pre {d['post_minus_pre']:+.2f}; paper direction {'✓' if d['matches_paper'] else '✗'})")
    lines.append("")

    # H6: margin under three protocols
    h6 = {}
    lines += ["**H6 (does MaRS's margin survive a like-for-like comparison?)** Margin = MaRS mean − best baseline mean.", "",
              "| benchmark | protocol | MaRS | best baseline | margin | 2 × MaRS std | survives |", "|---|---|---|---|---|---|---|"]
    for b in BENCHES:
        prot = {}
        # (a) paper protocol: all 8 baselines on post-norm default (from the main grid)
        mars_a = R.auroc("mars", "prenorm", b, seeds=S3)
        base_a = {m: R.auroc(m, "postnorm", b, seeds=S3) for m in MNAME if m != "mars"}
        prot["(a) paper: MaRS pre-norm, baselines post-norm"] = (mars_a, base_a)
        for c in ("prenorm", "postnorm"):
            prot[f"(b) same cache: {c}"] = (grid.get(("mars", b, c, False)),
                                           {m: grid.get((m, b, c, False)) for m in AUDIT if m != "mars"})
        best = {}
        for m in AUDIT + (("mahalanobis_fixed",) if b == "chest_cs" else ()):
            cands = [(st.fmean(v), v, (c, f)) for c, f in SETTINGS if (v := grid.get((m, b, c, f)))]
            if cands:
                best[m] = max(cands, key=lambda t: t[0])
        prot["(c) every method at its best setting"] = (best.get("mars", (None, None, None))[1],
                                                       {m: t[1] for m, t in best.items() if m != "mars"})
        h6[b] = {}
        for name, (mv, bases) in prot.items():
            bases = {m: v for m, v in bases.items() if v}
            if not mv or not bases:
                lines.append(f"| {BNAME[b]} | {name} | not run | | | | |")
                continue
            bm = max(bases, key=lambda m: st.fmean(bases[m]))
            margin = st.fmean(mv) - st.fmean(bases[bm])
            sd2 = 2 * (st.stdev(mv) if len(mv) > 1 else 0)
            surv = margin > sd2
            h6[b][name] = {"mars": st.fmean(mv), "best_baseline": bm, "best_value": st.fmean(bases[bm]),
                           "margin": margin, "two_sd": sd2, "survives": surv}
            bname = "Mahalanobis++ (fixed labels)" if bm == "mahalanobis_fixed" else MNAME[bm]
            if name.startswith("(c)"):
                bname += f" [{best[bm][2][0]}, {'flipped' if best[bm][2][1] else 'default'} std]"
                mlabel = f"{st.fmean(mv):.2f} [{best['mars'][2][0]}, {'flipped' if best['mars'][2][1] else 'default'} std]"
            else:
                mlabel = f"{st.fmean(mv):.2f}"
            lines.append(f"| {BNAME[b]} | {name} | {mlabel} | {bname} {st.fmean(bases[bm]):.2f} | {margin:+.2f} | "
                         f"{sd2:.2f} | {'yes' if surv else 'no'} |")
    out["H6"] = h6
    lines += ["", "Protocol (c) picks each method's best setting on the test data, which flatters every method "
              "equally; it is an upper bound for each, not a tuned result.", ""]

    # H7: MaRS vs AE on the same cache, default std (both std on)
    h7 = {}
    for b in BENCHES:
        for c in ("prenorm", "postnorm"):
            a, e = grid.get(("mars", b, c, False)), grid.get(("ae", b, c, False))
            if a and e:
                h7[f"{b}/{c}"] = st.fmean(a) - st.fmean(e)
    chest = [h7.get("chest_cs/prenorm"), h7.get("chest_cs/postnorm")]
    v7 = "not run" if None in chest else ("SUPPORTED" if all(x >= 1 for x in chest) else "REFUTED")
    out["H7"] = {"verdict": v7, "mars_minus_ae": h7}
    lines += [f"**H7 (MaRS beats AE by ≥ 1 point on chest on the same cache):** {v7}. MaRS − AE: "
              + ", ".join(f"{k} {v:+.2f}" for k, v in h7.items())
              + ". The paper's protocol compares MaRS pre-norm with AE post-norm: "
              + (f"{st.fmean(R.auroc('mars','prenorm','chest_cs',seeds=S3)) - st.fmean(R.auroc('ae','postnorm','chest_cs',seeds=S3)):+.2f} on chest."
                 if R.auroc('ae', 'postnorm', 'chest_cs') else "—"), ""]
    return out, lines, grid


# ---------------------------------------------------------------- Experiment 3
BACKBONES = ("vit_s16", "vit_b16", "dinov3_s16", "dinov3_b16")
BASES = ("mahalanobis", "pca_residual", "knn", "ae")


def audit_backbones(R: Runs):
    """Exploratory (added 11 Dec, not pre-registered): the H6 comparison for every backbone.
    'paper' = each method at the paper's setting; 'same' = every method on MaRS's preprocessing (pre-norm, std on);
    'best' = each method at its best of the four settings (selected on test data: an upper bound for all)."""
    def val(m, b, bb, cache, std_on):
        default_on = m in ("mars", "ae")
        c = cache if std_on == default_on else flip(m, cache)
        v = R.auroc(m, c, b, backbone=bb, seeds=S3 if m in ("mars", "ae") else [0])
        return st.fmean(v) if v else None

    rows, lines = [], ["## Experiment 2b (exploratory): the fairness audit on every backbone", "",
                       "Not pre-registered (added 11 Dec after the backbone results). Margin = MaRS − best of "
                       "Mahalanobis++, Residual, kNN, AE. *paper*: each method at the paper's setting. *same*: every "
                       "method on MaRS's preprocessing (pre-norm, standardisation on). *best*: each method at its best "
                       "of the four settings, chosen on test data (an upper bound for every method).", "",
                       "| backbone | benchmark | MaRS (paper) | margin, paper | margin, same | margin, best | best baseline (setting) |",
                       "|---|---|---|---|---|---|---|"]
    settings = [(c, on) for c in ("prenorm", "postnorm") for on in (True, False)]
    for bb in BACKBONES:
        for b in BENCHES:
            mars = val("mars", b, bb, "prenorm", True)
            paper_b = {m: val(m, b, bb, "postnorm", m == "ae") for m in BASES}
            same_b = {m: val(m, b, bb, "prenorm", True) for m in BASES}
            all_b = {(m, c, on): val(m, b, bb, c, on) for m in BASES for c, on in settings}
            mars_best = max((v for v in (val("mars", b, bb, c, on) for c, on in settings) if v is not None), default=None)
            complete = mars is not None and all(v is not None for v in all_b.values())
            if not complete:
                lines.append(f"| {bb} | {BNAME[b]} | {'not run' if mars is None else f'{mars:.2f}'} | incomplete | | | |")
                continue
            pb = max(paper_b, key=paper_b.get); sb = max(same_b, key=same_b.get); ab = max(all_b, key=all_b.get)
            r = {"backbone": bb, "benchmark": b, "mars": mars, "mars_best": mars_best,
                 "paper_margin": mars - paper_b[pb], "paper_best": pb,
                 "same_margin": mars - same_b[sb], "same_best": sb,
                 "best_margin": mars_best - all_b[ab], "best_best": f"{ab[0]} {ab[1]} std {'on' if ab[2] else 'off'}",
                 "best_value": all_b[ab]}
            rows.append(r)
            lines.append(f"| {bb} | {BNAME[b]} | {mars:.2f} | {r['paper_margin']:+.2f} | {r['same_margin']:+.2f} | "
                         f"{r['best_margin']:+.2f} | {MNAME[ab[0]]} {all_b[ab]:.2f} ({ab[1]}, std {'on' if ab[2] else 'off'}) |")
    lines.append("")
    return rows, lines


LAYERS = list(range(12))
LSET = {"mars": ("prenorm", S3), "ae": ("prenorm", S3), "mahalanobis": ("postnorm", [0])}


def layer_sweep(R: Runs):
    """Experiment 6 (Amendment 1): input-layer sweep, ViT-S/16."""
    out, lines = {}, ["## Experiment 6: can MaRS be improved by choosing the input layer?", "",
                      "Pre-registered in Amendment 1 (11 Dec). ViT-S/16, MaRS and AE pre-norm with standardisation "
                      "(seeds 0–2), Mahalanobis++ post-norm (once). Upstream's AE always reconstructs layer 11, so at "
                      "layer l MaRS scores the error of predicting layer 11 from layer l.", ""]
    curves = {}
    for b in BENCHES:
        for m, (c, seeds) in LSET.items():
            curves[(m, b)] = {l: (st.fmean(v) if (v := R.at_layer(m, c, b, l, seeds=seeds)) else None) for l in LAYERS}
    lines += ["| layer | " + " | ".join(f"{MNAME[m]} {BNAME[b].split(' (')[0]}" for b in BENCHES for m in LSET) + " |",
              "|---" * (1 + 2 * len(LSET)) + "|"]
    for l in LAYERS:
        lines.append(f"| {l} | " + " | ".join("—" if curves[(m, b)][l] is None else f"{curves[(m, b)][l]:.2f}"
                                             for b in BENCHES for m in LSET) + " |")
    lines.append("")
    complete = all(v is not None for cv in curves.values() for v in cv.values())
    out["curves"] = {f"{m}/{b}": cv for (m, b), cv in curves.items()}
    if not complete:
        lines += ["Sweep incomplete; verdicts not computed.", ""]
        out["complete"] = False
        return out, lines
    out["complete"] = True
    best = {k: max(cv, key=cv.get) for k, cv in curves.items()}
    res = {}
    for b in BENCHES:
        other = [x for x in BENCHES if x != b][0]
        mc = curves[("mars", b)]
        tl = best[("mars", other)]
        res[b] = {"layer11": mc[11], "oracle_layer": best[("mars", b)], "oracle": mc[best[("mars", b)]],
                  "transfer_layer": tl, "transfer": mc[tl],
                  "maha_layer11": curves[("mahalanobis", b)][11],
                  "maha_oracle_layer": best[("mahalanobis", b)], "maha_oracle": curves[("mahalanobis", b)][best[("mahalanobis", b)]],
                  "ae_oracle_layer": best[("ae", b)], "ae_oracle": curves[("ae", b)][best[("ae", b)]]}
    out["by_benchmark"] = res
    lines += ["| benchmark | MaRS layer 11 (paper) | MaRS oracle layer | MaRS transfer layer | Maha++ layer 11 | Maha++ oracle layer |",
              "|---|---|---|---|---|---|"]
    for b, r in res.items():
        lines.append(f"| {BNAME[b]} | {r['layer11']:.2f} | {r['oracle']:.2f} (L{r['oracle_layer']}) | "
                     f"{r['transfer']:.2f} (L{r['transfer_layer']}) | {r['maha_layer11']:.2f} | "
                     f"{r['maha_oracle']:.2f} (L{r['maha_oracle_layer']}) |")
    lines.append("")
    gain = {b: r["oracle"] - r["layer11"] for b, r in res.items()}
    h11 = any(g >= 1 for g in gain.values())
    tgain = {b: r["transfer"] - r["layer11"] for b, r in res.items()}
    h12 = all(g >= 0 for g in tgain.values())
    rc = res["chest_cs"]
    m11, mor = rc["layer11"] - rc["maha_layer11"], rc["oracle"] - rc["maha_oracle"]
    h13 = mor >= m11
    out.update({"H11": {"verdict": "SUPPORTED" if h11 else "REFUTED", "oracle_gain": gain},
                "H12": {"verdict": "SUPPORTED" if h12 else "REFUTED", "transfer_gain": tgain},
                "H13": {"verdict": "SUPPORTED" if h13 else "REFUTED", "margin_layer11": m11, "margin_oracle": mor}})
    lines += [f"**H11 (oracle layer beats layer 11 by ≥ 1 point somewhere):** {out['H11']['verdict']}. Gain: "
              + ", ".join(f"{BNAME[b]} {g:+.2f}" for b, g in gain.items()) + ".",
              f"**H12 (transfer-selected layer ≥ layer 11 on both):** {out['H12']['verdict']}. Change: "
              + ", ".join(f"{BNAME[b]} {g:+.2f}" for b, g in tgain.items()) + ".",
              f"**H13 (MaRS's chest margin over Maha++ at oracle layers ≥ at layer 11):** {out['H13']['verdict']} "
              f"({mor:+.2f} vs {m11:+.2f}).", ""]
    return out, lines


def spectrum(res_dir: Path, R: Runs):
    f = res_dir / "residual_spectrum" / "summary.json"
    lines = ["## Experiment 3: residual-space analysis (paper Fig. 2, on chest and derma)", ""]
    if not f.exists():
        return {"verdict": "not run"}, lines + ["Not run.", ""]
    rows = json.loads(f.read_text())
    lines += ["Mean ± std over seeds 0–2 of the MaRS autoencoder (default std). k90 = principal components holding 90% "
              "of the ID-train residual variance (of D = 384). ρ ratio = mean OOD/ID energy ratio on the low-variance PCs "
              "÷ on the high-variance PCs (paper: 1.64 on MIDOG + FNAC2019). Subspace AUROCs score MaRS using only "
              "that subspace.", "",
              "| benchmark | cache | k90 | k90 / D | ρ ratio low/high | AUROC MaRS | AUROC high-var PCs only | AUROC low-var PCs only | AUROC L2 |",
              "|---|---|---|---|---|---|---|---|---|"]
    out = {}
    for b in BENCHES:
        for c in ("prenorm", "postnorm"):
            g = [r for r in rows if r["benchmark"] == b and r["cache"] == c]
            if not g:
                continue
            col = lambda k, s=1: [s * r[k] for r in g]  # noqa: E731
            out[f"{b}/{c}"] = {k: mean_sd(col(k))[0] for k in
                               ("k90", "k90_fraction", "rho_ratio_low_over_high", "auroc_mars_full",
                                "auroc_mars_high_subspace", "auroc_mars_low_subspace", "auroc_l2")}
            out[f"{b}/{c}"]["per_seed"] = g
            lines.append(f"| {BNAME[b]} | {c} | {fmt(col('k90'),1)} | {fmt(col('k90_fraction'))} | "
                         f"{fmt(col('rho_ratio_low_over_high'))} | {fmt(col('auroc_mars_full',100))} | "
                         f"{fmt(col('auroc_mars_high_subspace',100))} | {fmt(col('auroc_mars_low_subspace',100))} | "
                         f"{fmt(col('auroc_l2',100))} |")
    # sanity: recomputed full MaRS AUROC equals the stored result (same checkpoint)
    chk = []
    for r in rows:
        stored = R.auroc("mars", r["cache"], r["benchmark"], seeds=[r["seed"]])
        if stored:
            chk.append(abs(stored[0] - 100 * r["auroc_mars_full"]))
    lines += ["", f"Check: recomputed MaRS AUROC vs the stored result, max |difference| = "
                  f"{max(chk):.4f} points over {len(chk)} runs." if chk else "", ""]
    ch = [r for r in rows if r["benchmark"] == "chest_cs" and r["cache"] == "prenorm"]
    h8 = ("not run" if not ch else
          ("SUPPORTED" if all(r["anisotropic_lt_one_third"] and r["rho_ratio_low_over_high"] > 1 for r in ch) else "REFUTED"))
    h9 = {}
    for b in BENCHES:
        pre = [r["k90"] for r in rows if r["benchmark"] == b and r["cache"] == "prenorm"]
        post = [r["k90"] for r in rows if r["benchmark"] == b and r["cache"] == "postnorm"]
        if pre and post:
            h9[b] = {"k90_pre": st.fmean(pre), "k90_post": st.fmean(post), "pre_more_anisotropic": st.fmean(pre) < st.fmean(post)}
    v9 = "not run" if not h9 else ("SUPPORTED" if all(v["pre_more_anisotropic"] for v in h9.values()) else
                                   ("PARTIAL" if any(v["pre_more_anisotropic"] for v in h9.values()) else "REFUTED"))
    out["H8"], out["H9"] = h8, {"verdict": v9, **h9}
    lines += [f"**H8 (chest residuals anisotropic and OOD energy concentrated in low-variance PCs, all seeds):** {h8}.",
              f"**H9 (pre-norm residuals more anisotropic than post-norm):** {v9}. "
              + ", ".join(f"{BNAME[b]}: k90 pre {v['k90_pre']:.1f} vs post {v['k90_post']:.1f}" for b, v in h9.items()), ""]
    return out, lines


# ---------------------------------------------------------------- Experiment 4
def wilcoxon(R: Runs):
    lines = ["## Experiment 4: paired Wilcoxon signed-rank test, MaRS vs Mahalanobis++", "",
             "The paper's † uses 3 seeds × 5 splits (15 pairs). Ours uses the 2 MedMNIST benchmarks only. "
             "Mahalanobis++ is deterministic, so each pair is (MaRS seed s on benchmark b, Mahalanobis++ on b). "
             "Two-sided. With 6 pairs the smallest attainable p is 0.031.", "",
             "| pairs | Mahalanobis++ chest labels | n | MaRS wins | median MaRS − Maha | p (AUROC) | p (FPR@95) |",
             "|---|---|---|---|---|---|---|"]
    out = {}
    for seeds, sname in ((S3, "seeds 0–2"), (S10, "seeds 0–9")):
        for lab, ccache in (("original", "postnorm"), ("fixed", "postnorm_binlabel")):
            da, df = [], []
            for b in BENCHES:
                mcache = ccache if b == "chest_cs" else "postnorm"
                d = R.idx.get(("mahalanobis", mcache, b, "vit_s16"), {})
                mr = R.idx.get(("mars", "prenorm", b, "vit_s16"), {})
                if not d:
                    continue
                ref = d[0 if 0 in d else sorted(d)[0]]
                for s in seeds:
                    if s in mr:
                        da.append(100 * (mr[s]["AUROC"] - ref["AUROC"]))
                        df.append(100 * (ref["FPR95"] - mr[s]["FPR95"]))  # positive = MaRS better (lower FPR)
            if len(da) < 2:
                continue
            pa = float(stats.wilcoxon(da).pvalue)
            pf = float(stats.wilcoxon(df).pvalue)
            key = f"{sname}/{lab}"
            out[key] = {"n": len(da), "mars_wins": int(sum(x > 0 for x in da)), "median_diff": float(np.median(da)),
                        "p_auroc": pa, "p_fpr95": pf}
            lines.append(f"| {sname} × 2 benchmarks | {lab} | {len(da)} | {out[key]['mars_wins']}/{len(da)} | "
                         f"{np.median(da):+.2f} | {fp(pa)} | {fp(pf)} |")
    lines.append("")
    return out, lines


# ---------------------------------------------------------------- Experiment 5
def backbones(R: Runs):
    lines = ["## Experiment 5: backbones (paper Fig. 3 left)", "",
             "AUROC %, seeds 0–2. MaRS pre-norm, Mahalanobis++ post-norm (paper protocol).", "",
             "| backbone | benchmark | MaRS | Mahalanobis++ | Mahalanobis++ (fixed labels) | MaRS − Maha++ |",
             "|---|---|---|---|---|---|"]
    out, h10 = {}, []
    for bb in ("vit_s16", "vit_b16", "dinov3_s16", "dinov3_b16"):
        for b in BENCHES:
            mv = R.auroc("mars", "prenorm", b, bb, seeds=S3)
            hv = R.auroc("mahalanobis", "postnorm", b, bb, seeds=S3)
            fv = R.auroc("mahalanobis", "postnorm_binlabel", b, bb, seeds=S3) if b == "chest_cs" else []
            if not mv and not hv:
                lines.append(f"| {bb} | {BNAME[b]} | not run | not run | | |")
                continue
            d = (st.fmean(mv) - st.fmean(hv)) if (mv and hv) else None
            out[f"{bb}/{b}"] = {"mars": mv, "maha": hv, "maha_fixed": fv, "diff": d}
            lines.append(f"| {bb} | {BNAME[b]} | {fmt(mv)} | {fmt(hv[:1])} | {fmt(fv[:1]) if fv else '—'} | "
                         f"{'' if d is None else f'{d:+.2f}'} |")
            if b == "chest_cs" and d is not None:
                h10.append(d >= 0)
    v = "not run" if not h10 else ("SUPPORTED" if all(h10) else "REFUTED")
    out["H10"] = v
    lines += ["", f"**H10 (MaRS ≥ Mahalanobis++ on chest for every backbone run):** {v} ({len(h10)} backbones).", ""]
    return out, lines


# ---------------------------------------------------------------- figures
def figures(R: Runs, grid, res_dir: Path, out_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return ["(matplotlib not available: no figures)"]
    made = []
    # 1. label fix: per-seed AUROC, original vs fixed
    fig, ax = plt.subplots(figsize=(7, 3.6))
    mars = R.auroc("mars", "prenorm", "chest_cs", seeds=S10)
    if mars:
        ax.axhspan(min(mars), max(mars), color="0.85", label="MaRS, seeds 0–9 range")
        ax.axhline(st.fmean(mars), color="0.4", lw=1)
    for i, m in enumerate(("msp", "odin", "vim", "mahalanobis")):
        for j, (lab, cache, col) in enumerate((("original", "postnorm", "#c0504d"), ("fixed", "postnorm_binlabel", "#2e75b6"))):
            v = R.auroc(m, cache, "chest_cs", seeds=S10)
            x = i + (j - 0.5) * 0.3
            ax.scatter([x] * len(v), v, color=col, s=18, label=f"{lab} labels" if i == 0 else None, zorder=3)
    ax.set_xticks(range(4), [MNAME[m] for m in ("msp", "odin", "vim", "mahalanobis")])
    ax.set_ylabel("AUROC (%)")
    ax.set_title("Chest X-ray: label-using baselines, original vs fixed labels (seeds 0–9)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_label_fix.png", dpi=200)
    plt.close(fig)
    made.append("fig_label_fix.png")

    # 2. Fig 3 right analogue: per method, pre-norm vs post-norm (default std), dumbbell per benchmark + mean
    ms = ("pca_residual", "mahalanobis", "knn", "ae", "mars")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, (title, benches) in zip(axes, (("Chest X-ray", ("chest_cs",)), ("Dermatoscopy", ("derma_semantic",)),
                                           ("Mean of the two", BENCHES))):
        for i, m in enumerate(ms):
            vals = []
            for c in ("prenorm", "postnorm"):
                v = [grid.get((m, b, c, False)) for b in benches]
                vals.append(st.fmean([st.fmean(x) for x in v]) if all(v) else np.nan)
            col = "#2e75b6" if m == "mars" else "0.45"
            ax.plot(vals, [i, i], color=col, lw=1.5, zorder=1)
            ax.scatter([vals[0]], [i], s=36, facecolor="white", edgecolor=col, lw=1.5, zorder=2,
                       label="pre-norm" if i == 0 else None)
            ax.scatter([vals[1]], [i], s=36, color=col, zorder=3, label="post-norm" if i == 0 else None)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", color="0.9")
        ax.set_xlabel("AUROC (%)")
    axes[0].set_yticks(range(len(ms)), [MNAME[m] for m in ms])
    axes[0].legend(fontsize=8, loc="lower left", frameon=False)
    fig.suptitle("Pre-norm (open) vs post-norm (filled) features, default standardisation", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_norm_audit.png", dpi=200)
    plt.close(fig)
    made.append("fig_norm_audit.png")

    # 3. Fig 2 analogue
    sp = res_dir / "residual_spectrum"
    files = [(b, sp / f"{b}_prenorm_vit_s16_s0.npz") for b in BENCHES]
    files = [(b, f) for b, f in files if f.exists()]
    if files:
        fig, axes = plt.subplots(len(files), 2, figsize=(9, 3.1 * len(files)), squeeze=False)
        for row, (b, f) in enumerate(files):
            a = np.load(f)
            k90 = int(np.searchsorted(a["cumvar"], 0.9) + 1)
            axes[row, 0].plot(a["cumvar"], color="k")
            axes[row, 0].axvline(k90, ls="--", color="0.5")
            axes[row, 0].set_title(f"{BNAME[b]}: CDF of residual eigenvalues", fontsize=9)
            axes[row, 0].set_xlabel("principal component")
            axes[row, 1].semilogy(a["msd_id"], label="ID", color="#ed7d31", lw=1)
            axes[row, 1].semilogy(a["msd_ood"], label="OOD", color="#4472c4", lw=1)
            axes[row, 1].axvline(k90, ls="--", color="0.5")
            axes[row, 1].set_title("mean squared residual deviation per PC", fontsize=9)
            axes[row, 1].legend(fontsize=8)
        fig.suptitle("Residual space of the MaRS autoencoder (pre-norm, seed 0)", fontsize=10)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_residual_spectrum.png", dpi=200)
        plt.close(fig)
        made.append("fig_residual_spectrum.png")

    # 4. backbones
    rows = [(bb, b) for bb in ("vit_s16", "vit_b16", "dinov3_s16", "dinov3_b16") for b in BENCHES
            if R.auroc("mars", "prenorm", b, bb)]
    if len({bb for bb, _ in rows}) > 1:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
        for ax, b in zip(axes, BENCHES):
            bbs = [bb for bb, bx in rows if bx == b]
            for k, (m, c, col) in enumerate((("mahalanobis", "postnorm", "#4472c4"), ("mars", "prenorm", "#ed7d31"))):
                vals = [st.fmean(R.auroc(m, c, b, bb, seeds=S3) or [np.nan]) for bb in bbs]
                ax.bar(np.arange(len(bbs)) + (k - 0.5) * 0.38, vals, 0.38, color=col, label=MNAME[m])
            ax.set_xticks(range(len(bbs)), bbs, fontsize=8)
            ax.set_title(BNAME[b], fontsize=9)
            ax.set_ylim(40 if b == "derma_semantic" else 80, None)
        axes[0].set_ylabel("AUROC (%)")
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_backbones.png", dpi=200)
        plt.close(fig)
        made.append("fig_backbones.png")
    # 6. layer sweep
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=False)
    any_layer = False
    for ax, b in zip(axes, BENCHES):
        for i, (m, (c, seeds)) in enumerate(LSET.items()):
            ys = [st.fmean(v) if (v := R.at_layer(m, c, b, l, seeds=seeds)) else np.nan for l in LAYERS]
            any_layer |= not all(np.isnan(ys))
            ax.plot(LAYERS, ys, marker="o", ms=3.5, lw=1.6 if m == "mars" else 1.1,
                    color="#2e75b6" if m == "mars" else ("0.35" if m == "mahalanobis" else "0.65"), label=MNAME[m])
        ax.set_title(BNAME[b], fontsize=10); ax.set_xlabel("input layer"); ax.set_xticks(LAYERS)
        ax.grid(color="0.92")
    axes[0].set_ylabel("AUROC (%)"); axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    if any_layer:
        fig.savefig(out_dir / "fig_layers.png", dpi=200); made.append("fig_layers.png")
    plt.close(fig)
    return made


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output_root", default=os.path.expandvars("$MARS_ASSETS/output"))
    p.add_argument("--results_dir", default=str(REPO / "results"))
    p.add_argument("--logs", default=str(REPO / "logs" / "runs"))
    args = p.parse_args()
    res_dir = Path(args.results_dir)
    out_dir = res_dir / "contribution"
    out_dir.mkdir(parents=True, exist_ok=True)
    for row in csv.DictReader((res_dir / "paper_numbers.csv").open()):
        if row["metric"] == "AUROC":
            PAPER[(row["method"], row["benchmark"])] = float(row["value"])

    runs = load_runs(Path(args.output_root))
    R = Runs(runs)
    summary, md = {}, ["# Contribution results", "",
                       "Generated by `scripts/contribution_analysis.py` from result files on disk; decision rules "
                       "from `PREREGISTRATION.md`. Backbone vit_s16, last layer, unless stated.", ""]
    s1, l1, rows1 = label_fix(R, Path(args.logs), res_dir)
    s2, l2, grid = norm_audit(R, None)
    s2b, l2b = audit_backbones(R)
    s6, l6 = layer_sweep(R)
    s3, l3 = spectrum(res_dir, R)
    s4, l4 = wilcoxon(R)
    s5, l5 = backbones(R)
    summary.update({"label_fix": s1, "norm_audit": s2, "audit_backbones": s2b, "spectrum": s3, "wilcoxon": s4,
                    "backbones": s5, "layers": s6})
    # the full audit grid, for the PDF report: std_on is the setting actually used, not "flipped"
    s2["grid"] = [{"method": m, "benchmark": b, "cache": c,
                   "std_on": (m in ("mars", "ae")) != bool(f), "auroc_values": v}
                  for (m, b, c, f), v in grid.items() if v]
    md += l1 + l2 + l2b + l3 + l4 + l5 + l6
    made = figures(R, grid, res_dir, out_dir)
    md += ["## Figures", ""] + [f"- `results/contribution/{f}`" for f in made] + [""]
    (out_dir / "summary.md").write_text("\n".join(md))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    with (out_dir / "label_fix.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "labels", "seed_set", "auroc_values", "val_acc_values"])
        for r in rows1:
            w.writerow([r["method"], r["labels"], "0-9", " ".join(f"{x:.4f}" for x in r["seeds_0_9"]),
                        " ".join(f"{x:.2f}" for x in r["val_acc"])])
    print("\n".join(md))


if __name__ == "__main__":
    main()
