#!/usr/bin/env python3
"""Verify the §3 pooling-invariant residual across all three attention streams.

For each model and each stream:
  * counterpart_1to1  — counterpart target tokens attending to their aligned 1:1 source word (Eqs. 1–3)
  * pooled_1to1       — all captured target tokens paired with each 1:1 source word (Eqs. 4–6)
  * one_to_zero_1to0  — all captured target tokens paired with each 1:0 source word (Eqs. 4–6)

Checks both soft (routing-weighted) and hard (top-k membership) max relative residuals across
layers, matching ``moe_attn/metrics.py::ExpertAccumulator.consistency_residual``:
    max_L | (sum_e num_{L,e} / sum_e den_{L,e}) - global_share_L | / |global_share_L|

Usage:
  python3 verify_pooling_invariant.py --captures-dir <dir_with_model_subdirs_or_zips> \
      --out-csv tables/pooling_invariant_residuals.csv \
      --out-json tables/pooling_invariant_residuals.json
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import zipfile
from collections import defaultdict
from typing import Iterator, Tuple

import numpy as np


MODELS = ("gptoss", "gemma4", "qwen3", "phi")
STREAMS = ("counterpart_1to1", "pooled_1to1", "one_to_zero_1to0")


def _load_npz_obj(z) -> dict:
    return {
        "layers": z["analysable_layers"].astype(int),
        "attn": z["attn"].astype(np.float64),
        "s": z["total_mass"].astype(np.float64),
        "ridx": z["router_idx"].astype(int),
        "rw": z["router_w"].astype(np.float64),
        "a_of_t": json.loads(str(z["a_of_t"])),
        "words": json.loads(str(z["tracked_words"])),
    }


def iter_model_captures(captures_root: str, model: str) -> Iterator[dict]:
    mdir = os.path.join(captures_root, model)
    zpath = os.path.join(captures_root, f"captures_{model}.zip")
    dir_fns = []
    if os.path.isdir(mdir):
        dir_fns = [f for f in os.listdir(mdir) if f.startswith("pair_") and f.endswith(".npz")]
    if dir_fns:
        dir_fns.sort(key=lambda s: int("".join(ch for ch in s if ch.isdigit()) or 0))
        for fn in dir_fns:
            with np.load(os.path.join(mdir, fn), allow_pickle=False) as z:
                yield _load_npz_obj(z)
    elif os.path.isfile(zpath):
        with zipfile.ZipFile(zpath) as zf:
            entries = [n for n in zf.namelist() if os.path.basename(n).startswith("pair_") and n.endswith(".npz")]
            if not entries:
                raise RuntimeError(
                    f"Model '{model}': archive '{zpath}' contains no pair_*.npz capture files."
                )
            entries.sort(key=lambda s: int("".join(ch for ch in os.path.basename(s) if ch.isdigit()) or 0))
            for n in entries:
                with np.load(io.BytesIO(zf.read(n)), allow_pickle=False) as z:
                    yield _load_npz_obj(z)
    else:
        raise FileNotFoundError(
            f"Model '{model}': no pair_*.npz capture files found in '{mdir}' "
            f"and no archive '{zpath}' found."
        )


def compute_model_residuals(captures_root: str, model: str) -> dict:
    # Per stream: hard_num[L], hard_den[L], soft_num[L], soft_den[L], glob_num[L], glob_den[L]
    # Because summing across experts e of cell_{L,e} equals summing each routed (e, w) contribution
    # into the layer total, we accumulate per-(L, e) explicitly to mirror ExpertAccumulator.
    hard = {st: defaultdict(lambda: np.zeros(2)) for st in STREAMS}
    soft = {st: defaultdict(lambda: np.zeros(2)) for st in STREAMS}
    glob = {st: defaultdict(lambda: np.zeros(2)) for st in STREAMS}
    n_pairs = 0

    for cap in iter_model_captures(captures_root, model):
        n_pairs += 1
        La, T, _ = cap["attn"].shape
        at_rows = [t for t in range(T) if cap["a_of_t"][t]]
        d_cols = [w["cols"] for w in cap["words"] if w["class"] == "direct"]
        o_cols = [w["cols"] for w in cap["words"] if w["class"] == "omission"]

        for i in range(La):
            L = int(cap["layers"][i])
            s = cap["s"][i]
            ridx = cap["ridx"][i]
            rw = cap["rw"][i]
            attn_i = cap["attn"][i]

            stream_inputs = []
            if at_rows:
                c_at = np.zeros(T)
                m_at = np.zeros(T)
                for t in at_rows:
                    c_at[t] = attn_i[t, cap["a_of_t"][t]].sum()
                    m_at[t] = 1.0
                stream_inputs.append(("counterpart_1to1", c_at, m_at))
            if d_cols:
                c_d = np.zeros(T)
                for cols in d_cols:
                    c_d += attn_i[:, cols].sum(axis=-1)
                stream_inputs.append(("pooled_1to1", c_d, np.full(T, float(len(d_cols)))))
            if o_cols:
                c_o = np.zeros(T)
                for cols in o_cols:
                    c_o += attn_i[:, cols].sum(axis=-1)
                stream_inputs.append(("one_to_zero_1to0", c_o, np.full(T, float(len(o_cols)))))

            for st, c_t, m_t in stream_inputs:
                live = (s > 0) & (m_t > 0)
                if not live.any():
                    continue
                g = glob[st][L]
                g[0] += c_t[live].sum()
                g[1] += (s[live] * m_t[live]).sum()
                live_idx = np.nonzero(live)[0]
                for t in live_idx:
                    ct = c_t[t]
                    st_mt = s[t] * m_t[t]
                    for e, w in zip(ridx[t].tolist(), rw[t].tolist()):
                        if e < 0:
                            continue
                        h = hard[st][(L, e)]
                        h[0] += ct
                        h[1] += st_mt
                        if w > 0:
                            sm = soft[st][(L, e)]
                            sm[0] += w * ct
                            sm[1] += w * st_mt

    if n_pairs == 0:
        raise RuntimeError(f"Model '{model}': no capture pairs loaded.")
    for st in STREAMS:
        if len(glob[st]) == 0:
            raise RuntimeError(
                f"Model '{model}': required stream '{st}' has no layers across {n_pairs} capture pairs."
            )

    def max_rel_resid(cells, gl) -> Tuple[float, float]:
        num = defaultdict(float)
        den = defaultdict(float)
        for (L, _e), v in cells.items():
            num[L] += float(v[0])
            den[L] += float(v[1])
        worst_rel = 0.0
        worst_abs = 0.0
        for L, gv in gl.items():
            if gv[1] <= 0 or den.get(L, 0.0) <= 0:
                continue
            g_share = float(gv[0] / gv[1])
            pooled = float(num[L] / den[L])
            diff = abs(pooled - g_share)
            denom = abs(g_share) if abs(g_share) > 1e-12 else 1.0
            worst_rel = max(worst_rel, diff / denom)
            worst_abs = max(worst_abs, diff)
        return worst_rel, worst_abs

    out = {"model": model, "n_pairs": n_pairs, "streams": {}}
    for st in STREAMS:
        h_rel, h_abs = max_rel_resid(hard[st], glob[st])
        s_rel, s_abs = max_rel_resid(soft[st], glob[st])
        out["streams"][st] = {
            "n_layers": len(glob[st]),
            "hard_max_rel_residual": h_rel,
            "soft_max_rel_residual": s_rel,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--captures-dir", required=True,
                    help="Directory containing <model>/pair_*.npz or captures_<model>.zip")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    results = {}
    rows = []
    for m in args.models:
        r = compute_model_residuals(args.captures_dir, m)
        results[m] = r
        for st in STREAMS:
            sr = r["streams"][st]
            row = {
                "model": m,
                "stream": st,
                "n_pairs": r["n_pairs"],
                "n_layers": sr["n_layers"],
                "hard_max_rel_residual": f"{sr['hard_max_rel_residual']:.3e}",
                "soft_max_rel_residual": f"{sr['soft_max_rel_residual']:.3e}",
            }
            rows.append(row)
            print(f"{m:7s} | {st:17s} | hard_rel={sr['hard_max_rel_residual']:.3e} "
                  f"| soft_rel={sr['soft_max_rel_residual']:.3e}",
                  flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
