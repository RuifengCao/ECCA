"""F4 — paired dAUC (attention AUC - frequency-baseline AUC) per model.

Reads delta_auc.json per model (produced by the D6 analysis: same words, per-
model baseline recomputed on that model's captured word set, pair-cluster
bootstrap n=400). Draws dAUC as points with 95% CI error bars, ordered by the
canonical model order, with a zero reference line. All four bars clear zero;
Qwen3 is the narrowest margin (lower bound +0.010).
"""
from __future__ import annotations

import json
import os

import numpy as np

import figstyle as fs


def main() -> str:
    args = fs.parse_args(__doc__)
    fs.apply_rcparams()
    import matplotlib.pyplot as plt

    models = fs.available_models(args.results)
    agg_path = os.path.join(args.results, "tables", "D6_D10_real_results.json")
    agg = json.load(open(agg_path, encoding="utf-8")) if os.path.exists(agg_path) else {}
    d = [
        fs.load_json(args.results, m, "delta_auc.json")
        if os.path.exists(fs.table_path(args.results, m, "delta_auc.json"))
        else agg[m]["d6"]
        for m in models
    ]
    delta = np.array([x["delta_auc"] for x in d])
    lo = np.array([x["ci_lo"] for x in d])
    hi = np.array([x["ci_hi"] for x in d])
    yerr = np.vstack([delta - lo, hi - delta])
    for m, x in zip(models, d):
        print(f"F4 {m}: dAUC={x['delta_auc']:+.3f} CI[{x['ci_lo']:+.3f},{x['ci_hi']:+.3f}] "
              f"(attn {x['auc_attention']:.3f} vs freq {x['auc_freq_same_words']:.3f})")

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    xpos = np.arange(len(models))
    ax.axhline(0.0, ls="--", lw=0.9, color="gray")
    for i, m in enumerate(models):
        ax.errorbar(xpos[i], delta[i], yerr=yerr[:, i:i + 1], fmt=fs.MARKERS[m],
                    ms=7, capsize=4, color=fs.COLORS[m], elinewidth=1.4)
    ax.set_xticks(xpos)
    ax.set_xticklabels([fs.LABELS[m] for m in models], rotation=12, ha="right")
    ax.set_ylabel(r"$\Delta$AUC (attention $-$ frequency)")
    ax.set_title("Attention beats the frequency baseline in all four models")
    ax.set_ylim(bottom=min(0, lo.min()) - 0.01)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    out = fs.ensure_out(args.out)
    path = f"{out}/F4_delta_auc.png"
    fig.savefig(path); plt.close(fig)
    print(f"F4 -> {path}")
    return path


if __name__ == "__main__":
    main()
