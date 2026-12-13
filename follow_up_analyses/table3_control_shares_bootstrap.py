#!/usr/bin/env python3
"""Bootstrap confidence intervals for Table 3 (three attention shares and two ratios).

Reproduces ``tables/ai_m3_absolute_shares_cis.json`` from the per-pair E2 captures
(CPU-only, numpy only, no PyTorch or model runs).

Capture order and random-position handling:
  * **Capture order:** Per-model ``pair_<id>.npz`` files are loaded in ascending numeric
    ``pair_id`` order (``int("".join(c for c in basename if c.isdigit()) or 0)``),
    matching ``moe_attn/cache_io.py::iter_captures``.
  * **Random-position control:** Replicates ``moe_attn/analysis.py::random_span_control``
    and ``positional_control`` exactly. A single RNG stream
    (``np.random.default_rng(control_seed)``, default ``42``) traverses the numerically
    ordered captures in ``(pair, analysable_layer_idx, target_token_t)`` order over target
    tokens ``t`` with non-empty gold-aligned source columns ``A(t)`` (``k = len(A(t))``)
    and empirical row mass ``total_mass[i, t] > 0``. For each such ``(i, t)``, ``k``
    source columns are drawn uniformly without replacement from the non-aligned tracked
    source columns ``setdiff1d(0..S-1, A(t))`` (falling back to sampling with replacement
    from ``0..S-1`` if fewer than ``k`` non-aligned columns exist). Positional spans
    deterministically select ``[lo, min(S, lo + k))`` where
    ``lo = max(0, round((t / (T - 1)) * (S - 1)) - k // 2)`` (``center = 0`` if ``T == 1``).
  * **Pair-cluster bootstrap:** Each pair's realized numerators (aligned, random span,
    positional) and denominator (``total_mass``) are summed once per pair and held fixed
    across bootstrap resamples. For each requested resample count (primary ``400``,
    cross-check ``2000``), ``np.random.default_rng(seed).integers(0, P, size=(n_boot, P))``
    resamples pairs with replacement and reports the 2.5th and 97.5th percentiles for all
    five quantities: ``aligned_share``, ``random_span_share``, ``positional_share``,
    ``aligned_over_random``, and ``aligned_over_positional``.

Usage:
  # Primary 400-resample CIs (seed 42):
  python3 table3_control_shares_bootstrap.py \
      --captures-dir <captures_root> --controls-dir ../tables \
      --n-boot 400 --seed 42 --out table3_cis_400.json

  # 2,000-resample cross-check (seed 42):
  python3 table3_control_shares_bootstrap.py \
      --captures-dir <captures_root> --controls-dir ../tables \
      --n-boot 2000 --seed 42 --out table3_cis_2000.json

  # Both 400 and 2,000 resamples in one pass (matches tables/ai_m3_absolute_shares_cis.json):
  python3 table3_control_shares_bootstrap.py \
      --captures-dir <captures_root> --controls-dir ../tables \
      --n-boot 400 2000 --seed 42 --out table3_cis.json

  # Offline self-test (synthetic captures + fail-fast empty-directory check):
  python3 table3_control_shares_bootstrap.py --selftest
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile
import zipfile
from typing import List, Tuple

import numpy as np


MODELS = ("gptoss", "gemma4", "qwen3", "phi")


def _pair_sort_key(path: str) -> int:
    digits = "".join(ch for ch in os.path.basename(path) if ch.isdigit())
    return int(digits) if digits else 0


def _list_capture_sources(captures_root: str, model: str) -> Tuple[str, str, List[str]]:
    """Return ``("dir", mdir, filenames)`` or ``("zip", zpath, entry_names)``.

    Falls back to ``captures_<model>.zip`` when ``<captures_root>/<model>/`` does not
    exist or contains no ``pair_*.npz`` files (e.g., the public metadata-only
    ``captures/`` directory). Raises an error naming the model if no captures exist.
    """
    mdir = os.path.join(captures_root, model)
    if os.path.isdir(mdir):
        fns = [f for f in os.listdir(mdir) if f.startswith("pair_") and f.endswith(".npz")]
        if fns:
            fns.sort(key=_pair_sort_key)
            return "dir", mdir, fns

    zpath = os.path.join(captures_root, f"captures_{model}.zip")
    if os.path.isfile(zpath):
        with zipfile.ZipFile(zpath) as zf:
            entries = [
                n for n in zf.namelist()
                if os.path.basename(n).startswith("pair_") and n.endswith(".npz")
            ]
        if not entries:
            raise RuntimeError(
                f"Model '{model}': archive '{zpath}' contains no pair_*.npz capture files."
            )
        entries.sort(key=_pair_sort_key)
        return "zip", zpath, entries

    raise FileNotFoundError(
        f"Model '{model}': no pair_*.npz capture files found in '{mdir}' "
        f"and no archive '{zpath}' found."
    )


def _accumulate_pair(attn: np.ndarray, total_mass: np.ndarray,
                     a_of_t: List[List[int]], rng_rand: np.random.Generator) -> Tuple[float, float, float, float]:
    La, T, S = attn.shape
    if S == 0 or T == 0:
        return 0.0, 0.0, 0.0, 0.0

    cols_all = np.arange(S)
    t_info = []
    for t in range(T):
        a = a_of_t[t]
        if not a:
            continue
        k = len(a)
        a_arr = np.asarray(a, dtype=np.intp)
        pool = np.setdiff1d(cols_all, a_arr, assume_unique=False)
        center = round((t / (T - 1)) * (S - 1)) if T > 1 else 0
        lo = max(0, center - k // 2)
        pcols = np.arange(lo, min(S, lo + k), dtype=np.intp)
        t_info.append((t, a_arr, k, pool, pcols))

    na = nr = np_ = den = 0.0
    for i in range(La):
        tm_i = total_mass[i]
        at_i = attn[i]
        for (t, a_arr, k, pool, pcols) in t_info:
            s = float(tm_i[t])
            if s <= 0.0:
                continue
            if pool.size >= k:
                rcols = rng_rand.choice(pool, size=k, replace=False)
            else:
                rcols = rng_rand.choice(cols_all, size=k, replace=True)
            row = at_i[t]
            na += float(row[a_arr].sum())
            nr += float(row[rcols].sum())
            np_ += float(row[pcols].sum())
            den += s
    return na, nr, np_, den


def _run_bootstrap(pair_num_a: np.ndarray, pair_num_r: np.ndarray,
                   pair_num_p: np.ndarray, pair_den: np.ndarray,
                   n_boot: int, seed: int) -> dict:
    P = len(pair_den)
    brng = np.random.default_rng(seed)
    idx = brng.integers(0, P, size=(n_boot, P))
    ba = np.empty(n_boot, dtype=np.float64)
    br = np.empty(n_boot, dtype=np.float64)
    bp = np.empty(n_boot, dtype=np.float64)
    bar = np.empty(n_boot, dtype=np.float64)
    bap = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        cnt = np.bincount(idx[b], minlength=P).astype(np.float64)
        d_b = cnt @ pair_den
        a_b = (cnt @ pair_num_a) / d_b
        r_b = (cnt @ pair_num_r) / d_b
        p_b = (cnt @ pair_num_p) / d_b
        ba[b] = a_b
        br[b] = r_b
        bp[b] = p_b
        bar[b] = a_b / r_b
        bap[b] = a_b / p_b

    def ci(arr: np.ndarray) -> List[float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [float(lo), float(hi)]

    return {
        "aligned_share_ci": ci(ba),
        "random_span_share_ci": ci(br),
        "positional_share_ci": ci(bp),
        "aligned_over_random_ci": ci(bar),
        "aligned_over_positional_ci": ci(bap),
    }


def compute_model_table3(captures_root: str, model: str, n_boots: List[int],
                         seed: int = 42, control_seed: int = 42,
                         controls_dir: str | None = None) -> dict:
    mode, src, names = _list_capture_sources(captures_root, model)
    n_pairs = len(names)
    if n_pairs == 0:
        raise RuntimeError(f"Model '{model}': no capture pairs loaded.")

    rng_rand = np.random.default_rng(control_seed)
    pair_num_a = np.zeros(n_pairs, dtype=np.float64)
    pair_num_r = np.zeros(n_pairs, dtype=np.float64)
    pair_num_p = np.zeros(n_pairs, dtype=np.float64)
    pair_den = np.zeros(n_pairs, dtype=np.float64)

    if mode == "dir":
        for pi, fn in enumerate(names):
            with np.load(os.path.join(src, fn), allow_pickle=False) as d:
                a_of_t = json.loads(str(d["a_of_t"].item()))
                na, nr, np_, den = _accumulate_pair(d["attn"], d["total_mass"], a_of_t, rng_rand)
            pair_num_a[pi], pair_num_r[pi], pair_num_p[pi], pair_den[pi] = na, nr, np_, den
    else:
        with zipfile.ZipFile(src) as zf:
            for pi, entry in enumerate(names):
                with np.load(io.BytesIO(zf.read(entry)), allow_pickle=False) as d:
                    a_of_t = json.loads(str(d["a_of_t"].item()))
                    na, nr, np_, den = _accumulate_pair(d["attn"], d["total_mass"], a_of_t, rng_rand)
                pair_num_a[pi], pair_num_r[pi], pair_num_p[pi], pair_den[pi] = na, nr, np_, den

    tot_den = float(pair_den.sum())
    if tot_den <= 0.0:
        raise RuntimeError(f"Model '{model}': total empirical attention mass is zero across {n_pairs} pairs.")

    aligned = float(pair_num_a.sum() / tot_den)
    rand_s = float(pair_num_r.sum() / tot_den)
    pos_s = float(pair_num_p.sum() / tot_den)

    out = {
        "n_pairs": n_pairs,
        "capture_order": "numeric_pair_id_ascending",
        "control_seed": control_seed,
        "bootstrap_seed": seed,
        "point": {
            "aligned_share": aligned,
            "random_span_share": rand_s,
            "positional_share": pos_s,
            "aligned_over_random": aligned / rand_s,
            "aligned_over_positional": aligned / pos_s,
        },
    }

    if controls_dir is not None:
        ctrl_path = os.path.join(controls_dir, model, "controls.json")
        if os.path.isfile(ctrl_path):
            with open(ctrl_path, encoding="utf-8") as f:
                ctrl = json.load(f)
            out["max_abs_diff_vs_controls_json"] = {
                "aligned": abs(aligned - ctrl["random_span"]["aligned_share"]),
                "random": abs(rand_s - ctrl["random_span"]["random_span_share"]),
                "positional": abs(pos_s - ctrl["positional"]["positional_share"]),
            }

    for nb in n_boots:
        out[f"boot_{nb}_seed{seed}"] = _run_bootstrap(
            pair_num_a, pair_num_r, pair_num_p, pair_den, n_boot=nb, seed=seed
        )
    return out


def selftest() -> bool:
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory(prefix="t3_selftest_") as td:
        # 1. Fail-fast test when directory exists but holds no pair_*.npz files
        empty_m = os.path.join(td, "gptoss")
        os.makedirs(empty_m, exist_ok=True)
        with open(os.path.join(empty_m, "capability.json"), "w", encoding="utf-8") as f:
            json.dump({"model_key": "gptoss"}, f)
        failed_properly = False
        try:
            compute_model_table3(td, "gptoss", [400], seed=42)
        except (FileNotFoundError, RuntimeError) as exc:
            failed_properly = "gptoss" in str(exc)
        assert failed_properly, "Expected error naming 'gptoss' for empty capture directory"

        # 2. Synthetic captures: numeric order + ZIP fallback when folder is empty
        zpath = os.path.join(td, "captures_gptoss.zip")
        with zipfile.ZipFile(zpath, "w") as zf:
            for pid in (10, 2, 100, 1, 20, 3):
                La, T, S = 2, 6, 6
                attn = rng.uniform(0.0, 0.05, size=(La, T, S)).astype(np.float32)
                a_of_t = [[0], [1], [], [3], [4, 5], []]
                for t, cols in enumerate(a_of_t):
                    if cols:
                        attn[:, t, cols] += 0.25
                tm = np.full((La, T), 4.0, dtype=np.float32)
                buf = io.BytesIO()
                np.savez_compressed(
                    buf,
                    analysable_layers=np.arange(La, dtype=np.int32),
                    attn=attn,
                    total_mass=tm,
                    a_of_t=np.str_(json.dumps(a_of_t)),
                    pair_id=np.int32(pid),
                )
                zf.writestr(f"captures/gptoss/pair_{pid}.npz", buf.getvalue())

        res_zip = compute_model_table3(td, "gptoss", [400, 2000], seed=42)
        assert res_zip["n_pairs"] == 6
        assert res_zip["point"]["aligned_over_random"] > 2.0
        assert res_zip["boot_400_seed42"]["aligned_over_random_ci"][0] > 1.0
        assert res_zip["boot_2000_seed42"]["aligned_over_positional_ci"][0] > 1.0

        # Determinism check
        res_zip2 = compute_model_table3(td, "gptoss", [400, 2000], seed=42)
        assert res_zip == res_zip2

    print("[selftest] table3_control_shares_bootstrap: PASSED (empty-dir fail-fast, ZIP fallback, determinism)")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--captures-dir",
                    help="Directory containing <model>/pair_*.npz or captures_<model>.zip")
    ap.add_argument("--controls-dir", default=None,
                    help="Optional tables/ directory containing <model>/controls.json for point-estimate check")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--n-boot", nargs="+", type=int, default=[400, 2000],
                    help="One or more bootstrap resample counts (default: 400 2000)")
    ap.add_argument("--seed", type=int, default=42,
                    help="Pair-cluster bootstrap RNG seed (default: 42)")
    ap.add_argument("--control-seed", type=int, default=42,
                    help="Random-span control RNG seed matching analysis.random_span_control (default: 42)")
    ap.add_argument("--out", default=None,
                    help="Optional path to write JSON output (written only after all models succeed)")
    ap.add_argument("--selftest", action="store_true",
                    help="Run offline self-test and exit")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(0 if selftest() else 1)

    if not args.captures_dir:
        ap.error("--captures-dir is required unless --selftest is specified")

    results = {}
    for m in args.models:
        r = compute_model_table3(
            args.captures_dir, m, n_boots=args.n_boot,
            seed=args.seed, control_seed=args.control_seed,
            controls_dir=args.controls_dir,
        )
        results[m] = r
        pt = r["point"]
        print(f"[{m}] n_pairs={r['n_pairs']} | aligned={pt['aligned_share']:.5f} "
              f"rand={pt['random_span_share']:.5f} pos={pt['positional_share']:.5f} "
              f"a/r={pt['aligned_over_random']:.3f} a/p={pt['aligned_over_positional']:.3f}",
              flush=True)
        for nb in args.n_boot:
            b = r[f"boot_{nb}_seed{args.seed}"]
            print(f"  boot_{nb}: a={b['aligned_share_ci']} r={b['random_span_share_ci']} "
                  f"p={b['positional_share_ci']} a/r={b['aligned_over_random_ci']} "
                  f"a/p={b['aligned_over_positional_ci']}", flush=True)

    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
