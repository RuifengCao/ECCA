"""F2 (main-text Figure 2) — per-(layer,expert) Pooled Lift_{1:1} vs Lift_{1:0} scatter.

Reads expert_direct.csv + expert_omission.csv per model, joins on (layer,expert)
keeping cells with count >= MIN_COUNT on both sides (the E5 well-sampled rule),
and draws a 2x2 log-log panel grid. The pre-registered hypothesis predicts mass
in the lower-right quadrant; the positive rank correlation leaves it empty.
The annotated per-panel rho reproduces E5's Spearman.
"""
from __future__ import annotations

import numpy as np

import figstyle as fs

MIN_COUNT = 20


def _cell_lifts(results: str, model: str):
    def read(name):
        out = {}
        for r in fs.load_rows(results, model, name):
            if int(float(r["count"])) >= MIN_COUNT:
                out[(int(float(r["layer"])), int(float(r["expert"])))] = float(r["lift_soft"])
        return out
    ld, lo = read("expert_direct.csv"), read("expert_omission.csv")
    common = sorted(set(ld) & set(lo))
    x = np.array([ld[c] for c in common])
    y = np.array([lo[c] for c in common])
    return x, y


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = x.argsort().argsort().astype(float)
    ry = y.argsort().argsort().astype(float)
    d = rx.std() * ry.std()
    return float(np.mean((rx - rx.mean()) * (ry - ry.mean())) / d) if d > 0 else float("nan")


def main() -> str:
    args = fs.parse_args(__doc__)
    fs.apply_rcparams()
    models = fs.available_models(args.results)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6))
    for ax, m in zip(axes.flat, models):
        x, y = _cell_lifts(args.results, m)
        rho = _spearman(x, y)
        print(f"F2 {m}: n={len(x)} rho={rho:+.3f}")
        ax.scatter(x, y, s=6, alpha=0.35, linewidths=0, color=fs.COLORS[m])
        ax.axhline(1.0, ls="--", lw=0.8, color="gray")
        ax.axvline(1.0, ls="--", lw=0.8, color="gray")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"Pooled Lift$_{1:1}$")
        ax.set_ylabel(r"Lift$_{1:0}$")
        ax.set_title(f"{fs.LABELS[m]}  ($\\rho={rho:+.2f}$, n={len(x)})")
        ax.grid(alpha=0.25, which="both")
    for ax in axes.flat[len(models):]:
        ax.axis("off")
    fig.tight_layout()
    out = fs.ensure_out(args.out)
    path = f"{out}/F2_lift_scatter.png"
    fig.savefig(path); plt.close(fig)
    print(f"F2 -> {path}")
    return path


if __name__ == "__main__":
    main()
