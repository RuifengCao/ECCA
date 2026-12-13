"""T-E7 — cross-model expert-concentration profile (the paper's Table tab:e7).

Reads, per model, ``expert_attention.csv`` (the E3 concept-attention stream —
NOT expert_direct.csv; the same recipe on the direct stream yields different
numbers) plus ``omission_vs_direct.json``, keeps WELL-SAMPLED cells
(count >= 20), and computes five dimensionless columns:

  Gini   — Gini coefficient of ``share_soft`` (how unevenly concept-attention
           mass spreads over (layer, expert) cells);
  p90    — 90th percentile of ``lift_soft``;
  max    — maximum ``lift_soft`` (the model's sharpest binding cell);
  %>1.5  — share of cells with ``lift_soft`` > 1.5;
  dir/om — pooled direct-over-omission ConceptShare ratio (E5 JSON field
           ``direct_over_omission``).

Prints every number it uses and writes a booktabs tabular fragment
(``T_e7_concentration.tex``) so the paper table is REGENERATED, never
hand-typed. One table = one file, mirroring the figure scripts.
"""
from __future__ import annotations

import numpy as np

import figstyle as fs

MIN_COUNT = 20


def _gini(x) -> float:
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def _profile(results: str, model: str) -> dict:
    rows = [r for r in fs.load_rows(results, model, "expert_attention.csv")
            if float(r["count"]) >= MIN_COUNT]
    share = [float(r["share_soft"]) for r in rows]
    lift = np.array([float(r["lift_soft"]) for r in rows])
    ovd = fs.load_json(results, model, "omission_vs_direct.json")
    return {"gini": _gini(share),
            "p90": float(np.percentile(lift, 90)),
            "max": float(lift.max()),
            "pct15": 100.0 * float(np.mean(lift > 1.5)),
            "dir_om": float(ovd["direct_over_omission"]),
            "n_cells": len(rows)}


def main() -> str:
    import argparse
    import csv

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=fs._DEFAULT_RESULTS,
                    help="results dir containing tables/<model>/*.{json,csv}")
    ap.add_argument("--out", default=f"{fs._DEFAULT_RESULTS}/figures",
                    help="directory to write outputs into")
    ap.add_argument("--write-csv", action="store_true",
                    help="also write E7_concentration_summary.csv alongside T_e7_concentration.tex")
    args = ap.parse_args()
    models = fs.available_models(args.results)
    lines = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             r"Model & Gini & $p_{90}$ & max & $\%{>}1.5$ & dir/om\\", r"\midrule"]
    profs = []
    for m in models:
        p = _profile(args.results, m)
        profs.append((m, p))
        print(f"T-E7 {m}: n_cells={p['n_cells']} Gini={p['gini']:.2f} "
              f"p90={p['p90']:.2f} max={p['max']:.2f} %>1.5={p['pct15']:.1f} "
              f"dir/om={p['dir_om']:.2f}")
        lines.append(f"{fs.LABELS[m]} & {p['gini']:.2f} & {p['p90']:.2f} & "
                     f"{p['max']:.2f} & {p['pct15']:.1f} & {p['dir_om']:.2f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out = fs.ensure_out(args.out)
    path = f"{out}/T_e7_concentration.tex"
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"T-E7 -> {path}")
    if args.write_csv:
        cpath = f"{out}/E7_concentration_summary.csv"
        with open(cpath, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["model", "gini", "p90", "max", "pct_gt_1p5",
                        "dir_om", "n_cells"])
            for m, p in profs:
                w.writerow([m, f"{p['gini']:.4f}", f"{p['p90']:.4f}",
                            f"{p['max']:.4f}", f"{p['pct15']:.2f}",
                            f"{p['dir_om']:.4f}", p["n_cells"]])
        print(f"T-E7 csv -> {cpath}")
    return path


if __name__ == "__main__":
    main()
