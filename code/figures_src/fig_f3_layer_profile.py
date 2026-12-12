"""F3 — share of BH-FDR-significant binding cells vs NORMALIZED depth.

Reads per_cell_significance.csv (layer, significant) + n_layers from
capability.json (falls back to max(layer)+1), and overlays one line per model on
a dimensionless x-axis layer/(L-1) in [0,1], so 24/30/48/32-layer models are
comparable. Shows binding is distributed across depth, not confined to a band.
"""
from __future__ import annotations

import json
import os

import figstyle as fs


def _profile(results: str, model: str):
    rows = fs.load_rows(results, model, "per_cell_significance.csv")
    by_layer: dict = {}
    for r in rows:
        lay = int(float(r["layer"]))
        sig = str(r.get("significant", "")).strip().lower() in ("true", "1", "yes")
        nt, ns = by_layer.get(lay, (0, 0))
        by_layer[lay] = (nt + 1, ns + (1 if sig else 0))
    n_layers = max(by_layer) + 1
    cap = fs.table_path(results, model, "").replace("/tables/", "/captures/") + "capability.json"
    cap = os.path.normpath(cap)
    if os.path.isfile(cap):
        try:
            n_layers = int(json.load(open(cap, encoding="utf-8"))["n_layers"])
        except Exception:
            pass
    xs = sorted(by_layer)
    depth = [x / max(n_layers - 1, 1) for x in xs]
    share = [by_layer[x][1] / by_layer[x][0] for x in xs]
    return depth, share, n_layers


def main() -> str:
    args = fs.parse_args(__doc__)
    fs.apply_rcparams()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for m in fs.available_models(args.results):
        depth, share, L = _profile(args.results, m)
        print(f"F3 {m}: {L} layers, {len(depth)} points, mean share={sum(share)/len(share):.2f}")
        ax.plot(depth, share, marker=fs.MARKERS[m], markersize=3, linewidth=1.2,
                color=fs.COLORS[m], label=f"{fs.LABELS[m]} ({L}L)")
    ax.set_xlabel("normalized depth  layer/(L-1)")
    ax.set_ylabel("share of significant cells (BH-FDR)")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    out = fs.ensure_out(args.out)
    path = f"{out}/F3_layer_profile.png"
    fig.savefig(path); plt.close(fig)
    print(f"F3 -> {path}")
    return path


if __name__ == "__main__":
    main()
