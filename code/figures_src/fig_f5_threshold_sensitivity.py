"""F5 (D7) — binding-expert mean Lift_omission vs binding threshold.

Reads threshold_sensitivity.csv per model (quantiles 50/75/90). Plots the mean
Lift_omission with its 95% CI at each quantile, one line per model, with a
reference line at Lift=1. Every CI stays above 1 and the point estimate rises
monotonically with the threshold; the pre-registered primary is the 75th
percentile (marked). This is the robustness view of the falsification.
"""
from __future__ import annotations

import numpy as np

import figstyle as fs


def main() -> str:
    args = fs.parse_args(__doc__)
    fs.apply_rcparams()
    import matplotlib.pyplot as plt

    models = fs.available_models(args.results)
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.axhline(1.0, ls="--", lw=0.9, color="gray", zorder=1)
    for m in models:
        rows = sorted(fs.load_rows(args.results, m, "threshold_sensitivity.csv"),
                      key=lambda r: int(r["quantile"]))
        q = np.array([int(r["quantile"]) for r in rows], float)
        mean = np.array([float(r["mean_lift_omission"]) for r in rows])
        lo = np.array([float(r["ci_lo"]) for r in rows])
        hi = np.array([float(r["ci_hi"]) for r in rows])
        print(f"F5 {m}: " + ", ".join(
            f"q{int(qq)} mean={mm:.3f} CI[{ll:.3f},{hh:.3f}]"
            for qq, mm, ll, hh in zip(q, mean, lo, hi)))
        jitter = (models.index(m) - 1.5) * 0.6      # separate overlapping bars
        ax.errorbar(q + jitter, mean, yerr=np.vstack([mean - lo, hi - mean]),
                    fmt=fs.MARKERS[m] + "-", ms=5, capsize=3, linewidth=1.2,
                    color=fs.COLORS[m], label=fs.LABELS[m])
    ax.axvline(75, ls=":", lw=0.9, color="black", alpha=0.5)
    ax.text(75, ax.get_ylim()[1], " pre-registered", fontsize=7, va="top", ha="left")
    ax.set_xticks([50, 75, 90])
    ax.set_xlabel(r"binding-expert threshold (percentile of Lift$_{\mathrm{direct}}$)")
    ax.set_ylabel(r"binding-expert mean Lift$_{\mathrm{omission}}$")
    ax.set_title("Falsification is robust to the binding threshold")
    ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout()
    out = fs.ensure_out(args.out)
    path = f"{out}/F5_threshold_sensitivity.png"
    fig.savefig(path); plt.close(fig)
    print(f"F5 -> {path}")
    return path


if __name__ == "__main__":
    main()
