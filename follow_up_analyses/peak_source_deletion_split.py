#!/usr/bin/env python3
"""peak_source_deletion_split.py — two CPU-only follow-up analyses on the E2 captures (no model runs).

Self-contained (numpy only; reads the moe_attn ``pair_<id>.npz`` schema directly).

  stream   Pre-registered disengagement test re-run with the one-to-one side
           restricted to gold-counterpart rows (Eqs. 1-2, target-side A(t) stream)
           instead of the pooled one-to-one stream used in Table 7. Same eligibility
           (>= 20 top-k-membership units in both streams), same quantile (75), same
           pair-cluster bootstrap (n=400, seed 42) as analysis.direct_vs_omission_contrast.
           Also re-computes the Table 7 pooled numbers as a reproduction check.

  e9       Follow-up analysis (§4.3): decomposes each counterpart-removal drop
             d = f_orig - f_edit into
             removal  = f_orig - f_orig_excl   (deleting the counterpart rows, no re-run)
             survivor = f_orig_excl - f_edit   (change among surviving target tokens)
           where f_orig_excl is the read-out over the original capture with the
           counterpart rows excluded, and f_edit comes from sham_cases.jsonl
           (field f_real). Also stratifies drops by whether the deleted counterpart
           or another target token originally supplied the maximum read-out.

Usage
  python3 peak_source_deletion_split.py stream --captures DIR/captures/gptoss --out gptoss_stream.json
  python3 peak_source_deletion_split.py e9 --captures DIR/captures/gptoss \
          --cases sham/gptoss_sham_cases.jsonl --out gptoss_e9.json
  python3 peak_source_deletion_split.py selftest
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

MIN_COUNT = 20
N_BOOT = 400
SEED = 42


# ----------------------------------------------------------------------------- io
def load_capture(path):
    z = np.load(path, allow_pickle=False)
    return {
        "layers": z["analysable_layers"].astype(int),
        "attn": z["attn"].astype(np.float64),            # [La, T, S]
        "s": z["total_mass"].astype(np.float64),         # [La, T]
        "ridx": z["router_idx"].astype(int),             # [La, T, K]
        "rw": z["router_w"].astype(np.float64),          # [La, T, K]
        "a_of_t": json.loads(str(z["a_of_t"])),
        "words": json.loads(str(z["tracked_words"])),
        "pair_id": int(z["pair_id"]),
    }


def iter_caps(d):
    fns = [f for f in os.listdir(d) if f.startswith("pair_") and f.endswith(".npz")]
    fns.sort(key=lambda s: int("".join(c for c in s if c.isdigit()) or 0))
    for f in fns:
        yield load_capture(os.path.join(d, f))


# ------------------------------------------------------------ per-pair stream sums
def pair_sums(cap, stream):
    """Per pair: soft {(L,e): [c, s]}, hard counts {(L,e): n}, global {L: [c, s]}.

    stream = "At"        target-side: unit per counterpart row t (A(t) non-empty),
                         c = sum_{j in A(t)} attn[t, j]                  (Eq. 1)
    stream = "direct" | "omission"
                         source-anchored: unit per (word w of that class, target row t),
                         c = sum_{j in cols(w)} attn[t, j]   (plan section 2.3; Table 4)
    Mirrors metrics.ExpertAccumulator.add_unit (units with s <= 0 skipped; padding -1
    skipped; soft adds only w > 0) but vectorised over rows.
    """
    soft = defaultdict(lambda: np.zeros(2)); hard = defaultdict(float); glob = defaultdict(lambda: np.zeros(2))
    La, T, S = cap["attn"].shape
    if stream == "At":
        rows = [t for t in range(T) if cap["a_of_t"][t]]
    else:
        wcols = [w["cols"] for w in cap["words"] if w["class"] == stream]
        if not wcols:
            return soft, hard, glob
    for i in range(La):
        L = int(cap["layers"][i])
        s = cap["s"][i]
        if stream == "At":
            if not rows:
                continue
            c_t = np.zeros(T); m_t = np.zeros(T)
            for t in rows:
                c_t[t] = cap["attn"][i, t, cap["a_of_t"][t]].sum(); m_t[t] = 1.0
        else:
            c_t = np.zeros(T)
            for cols in wcols:
                c_t += cap["attn"][i][:, cols].sum(axis=-1)      # [T]
            m_t = np.full(T, float(len(wcols)))          # units per row = number of words
        live = (s > 0) & (m_t > 0)
        if not live.any():
            continue
        g = glob[L]; g[0] += c_t[live].sum(); g[1] += (s[live] * m_t[live]).sum()
        for t in np.nonzero(live)[0]:
            for e, w in zip(cap["ridx"][i, t], cap["rw"][i, t]):
                if e < 0:
                    continue
                hard[(L, int(e))] += m_t[t]
                if w > 0:
                    v = soft[(L, int(e))]; v[0] += w * c_t[t]; v[1] += w * s[t] * m_t[t]
    return soft, hard, glob


def pooled(per_pair):
    soft = defaultdict(lambda: np.zeros(2)); hard = defaultdict(float); glob = defaultdict(lambda: np.zeros(2))
    for sp, hd, gb in per_pair:
        for k, v in sp.items(): soft[k] += v
        for k, v in hd.items(): hard[k] += v
        for k, v in gb.items(): glob[k] += v
    return soft, hard, glob


def lifts(pool, min_count=MIN_COUNT):
    soft, hard, glob = pool
    out = {}
    for k, n in hard.items():
        if n < min_count or k not in soft:
            continue
        L = k[0]; g = glob[L]
        if g[1] <= 0 or soft[k][1] <= 0 or g[0] <= 0:
            continue
        out[k] = (soft[k][0] / soft[k][1]) / (g[0] / g[1])
    return out


def spearman(x, y):
    def rank(a):
        o = a.argsort(); r = np.empty_like(o, float); r[o] = np.arange(len(a)); return r
    rx, ry = rank(np.asarray(x)), rank(np.asarray(y))
    d = rx.std() * ry.std()
    return float(np.mean((rx - rx.mean()) * (ry - ry.mean())) / d) if d > 0 else float("nan")


def binding_ci(pp_om, binding, n_boot=N_BOOT, seed=SEED):
    """Same estimator as analysis._binding_lift_ci: pair-cluster bootstrap of the mean
    one-to-zero lift over the binding cells (rng.integers resampling, seed 42)."""
    P = len(pp_om)
    cix = {c: j for j, c in enumerate(binding)}
    layers = sorted({L for L, _ in binding}); lix = {L: j for j, L in enumerate(layers)}
    NUM = np.zeros((P, len(binding))); DEN = np.zeros((P, len(binding)))
    GN = np.zeros((P, len(layers))); GD = np.zeros((P, len(layers)))
    for p, (sp, _hd, gb) in enumerate(pp_om):
        for c, v in sp.items():
            j = cix.get(c)
            if j is not None: NUM[p, j], DEN[p, j] = v
        for L, v in gb.items():
            j = lix.get(L)
            if j is not None: GN[p, j], GD[p, j] = v
    lay_of = np.array([lix[L] for L, _ in binding])
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    with np.errstate(invalid="ignore", divide="ignore"):
        for b in range(n_boot):
            cnt = np.bincount(rng.integers(0, P, size=P), minlength=P).astype(float)
            gs = (cnt @ GN) / (cnt @ GD); share = (cnt @ NUM) / (cnt @ DEN)
            lift = share / gs[lay_of]
            v = lift[np.isfinite(lift)]
            means[b] = v.mean() if v.size else np.nan
    means = means[np.isfinite(means)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_stream(cap_dir, quantile=75):
    caps = list(iter_caps(cap_dir))
    pp = {s: [pair_sums(c, s) for c in caps] for s in ("At", "direct", "omission")}
    L = {s: lifts(pooled(pp[s])) for s in pp}
    res = {"n_pairs": len(caps)}
    for name, one in (("table4_sourceanchored_reproduction", "direct"), ("counterpart_restricted_Eq1", "At")):
        cells = sorted(set(L[one]) & set(L["omission"]) & (set(L["direct"]) if one == "At" else set(L["direct"])))
        x = np.array([L[one][c] for c in cells]); y = np.array([L["omission"][c] for c in cells])
        thr = np.percentile(x, quantile)
        binding = [c for c, v in zip(cells, x) if v >= thr]
        lo, hi = binding_ci(pp["omission"], binding)
        yb = np.array([L["omission"][c] for c in binding])
        res[name] = {"n_cells": len(cells), "spearman_rho": round(spearman(x, y), 4),
                     "n_top": len(binding), "mean_lift_1to0_top": round(float(yb.mean()), 4),
                     "ci95": [round(lo, 4), round(hi, 4)],
                     "frac_top_with_lift_1to0_below_1": round(float((yb < 1).mean()), 4),
                     "prediction1_holds(rho<0)": bool(spearman(x, y) < 0),
                     "prediction2_holds(ci_hi<1)": bool(hi < 1)}
    return res


# --------------------------------------------------------------------------- e9
def readout(cap, cols, exclude_rows=()):
    """analysis._peak_incoming with optional excluded rows; also returns the argmax."""
    best, arg = 0.0, None
    La, T, _ = cap["attn"].shape
    ex = set(exclude_rows)
    for i in range(La):
        s = cap["s"][i]
        v = cap["attn"][i][:, cols].sum(axis=-1)
        for t in range(T):
            if t in ex or s[t] <= 0:
                continue
            val = v[t] / s[t]
            if val > best:
                best, arg = val, (int(cap["layers"][i]), t)
    return best, arg


def boot_median(x, n_boot=N_BOOT, seed=SEED):
    x = np.asarray(x); rng = np.random.default_rng(seed)
    meds = np.array([np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)])
    return float(np.median(x)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def sign_p(x):
    from math import comb
    pos = int((np.asarray(x) > 0).sum()); neg = int((np.asarray(x) < 0).sum()); n = pos + neg
    if n == 0:
        return float("nan")
    k = max(pos, neg)
    tail = sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n
    return float(min(1.0, 2 * tail))


def legacy_word_ids(features_path):
    """pair_id -> [(src_word_id, attention_feat), ...] in the order of the capture's
    tracked words. Legacy captures (no src_word_id in tracked_words) are keyed through
    the per-word feature table, whose rows follow the capture order; each match is
    verified by the read-out value itself."""
    import csv
    m = defaultdict(list)
    with open(features_path) as f:
        for r in csv.DictReader(f):
            m[int(r["pair_id"])].append((int(r["src_word_id"]), float(r["attention_feat"])))
    return m


def run_e9(cap_dir, cases_path, features_path=None):
    cases = [json.loads(l) for l in open(cases_path)]
    cases = [c for c in cases if c.get("f_orig") is not None and c.get("f_real") is not None]
    ids = legacy_word_ids(features_path) if features_path else {}
    rec, miss = [], defaultdict(int)
    feat_dev = []
    for c in cases:
        p = os.path.join(cap_dir, f"pair_{c['pair_id']}.npz")
        if not os.path.exists(p):
            miss["capture_missing"] += 1; continue
        cap = load_capture(p)
        words = cap["words"]
        if words and "src_word_id" not in words[0]:
            order = ids.get(c["pair_id"])
            if not order or len(order) != len(words):
                miss["legacy_ids_unresolved"] += 1; continue
            words = [dict(w, src_word_id=sid, feat=fv) for w, (sid, fv) in zip(words, order)]
        w = [x for x in words if x.get("src_word_id") == c["src_word_id"]]
        if not w:
            miss["word_not_tracked"] += 1; continue
        cols = w[0]["cols"]
        cp_rows = [t for t, a in enumerate(cap["a_of_t"]) if a and sorted(a) == sorted(cols)]
        if not cp_rows:
            miss["no_counterpart_rows"] += 1; continue
        f_full, arg = readout(cap, cols)
        f_excl, _ = readout(cap, cols, cp_rows)
        if "feat" in w[0]:
            feat_dev.append(abs(f_full - w[0]["feat"]))
        removal = f_full - f_excl
        rec.append({"pair_id": c["pair_id"], "f_full_E2": f_full, "f_orig_case": c["f_orig"],
                    "argmax_in_counterpart": bool(arg is not None and arg[1] in cp_rows),
                    "removal": removal,
                    "survivor_A": f_excl - c["f_real"],            # E2 surviving max - edited (re-run)
                    "survivor_B": c["d_real"] - removal,           # re-run drop - E2 removal part
                    "d_total_case": c["d_real"], "dev": c["f_orig"] - f_full})
    if not rec:
        return {"n": 0, "missing": dict(miss)}
    R = {k: np.array([r[k] for r in rec], float)
         for k in ("removal", "survivor_A", "survivor_B", "d_total_case", "dev", "f_orig_case")}
    am = np.array([r["argmax_in_counterpart"] for r in rec])
    out = {"n": len(rec), "missing": dict(miss),
           "legacy_id_check_max_abs_feat_diff": float(max(feat_dev)) if feat_dev else None,
           "cross_run": {"median_abs_dev_f_orig_case_minus_E2": float(np.median(np.abs(R["dev"]))),
                         "median_rel_abs_dev": float(np.median(np.abs(R["dev"]) / R["f_orig_case"])),
                         "frac_abs_dev_lt_1e-4": float((np.abs(R["dev"]) < 1e-4).mean())},
           "frac_argmax_in_counterpart": float(am.mean()),
           "share_of_total_drop_from_removal": float(R["removal"].sum() / R["d_total_case"].sum())}
    for k in ("d_total_case", "removal", "survivor_A", "survivor_B"):
        m, lo, hi = boot_median(R[k])
        out[k] = {"median": m, "ci95": [lo, hi], "frac_pos": float((R[k] > 0).mean()),
                  "sign_p": sign_p(R[k])}
    for name, sel in (("argmax_on_counterpart", am), ("argmax_elsewhere", ~am)):
        if sel.sum() >= 5:
            out[f"strata_{name}"] = {"n": int(sel.sum()),
                                     "median_d_total": float(np.median(R["d_total_case"][sel])),
                                     "median_removal": float(np.median(R["removal"][sel])),
                                     "median_survivor_B": float(np.median(R["survivor_B"][sel])),
                                     "frac_drop": float((R["d_total_case"][sel] > 0).mean())}
    return out


# ---------------------------------------------------------------------- selftest
def _synthetic(dirpath, n_pairs=60, La=3, T=9, K=2, E=6, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(dirpath, exist_ok=True)
    cases = []
    for p in range(n_pairs):
        # words: two direct (cols [0,1] and [2]), two omission (cols [3] and [4,5])
        words = [{"class": "direct", "src_word_id": 0, "cols": [0, 1]},
                 {"class": "direct", "src_word_id": 1, "cols": [2]},
                 {"class": "omission", "src_word_id": 2, "cols": [3]},
                 {"class": "omission", "src_word_id": 3, "cols": [4, 5]}]
        a_of_t = [[] for _ in range(T)]; a_of_t[2] = [0, 1]; a_of_t[3] = [0, 1]; a_of_t[6] = [2]
        attn = rng.uniform(0, 0.05, (La, T, 6))
        attn[:, 2, 0:2] += 0.2; attn[:, 6, 2] += 0.15            # counterpart binding
        s = np.full((La, T), 4.0)
        ridx = np.stack([rng.permutation(E)[:K] for _ in range(La * T)]).reshape(La, T, K)
        rw = rng.dirichlet(np.ones(K), size=(La, T))
        np.savez_compressed(os.path.join(dirpath, f"pair_{p}.npz"),
                            analysable_layers=np.arange(La, dtype=np.int32), attn=attn.astype(np.float32),
                            total_mass=s.astype(np.float32), router_idx=ridx.astype(np.int32),
                            router_w=rw.astype(np.float32), a_of_t=np.str_(json.dumps(a_of_t)),
                            tracked_words=np.str_(json.dumps(words)), n_experts=np.int32(E),
                            top_k=np.int32(K), pair_id=np.int32(p), has_sink=np.bool_(False))
        cap = load_capture(os.path.join(dirpath, f"pair_{p}.npz"))
        f0, _ = readout(cap, [0, 1])
        cases.append({"pair_id": p, "src_word_id": 0, "f_orig": f0, "f_real": f0 * 0.8, "d_real": f0 * 0.2})
    with open(os.path.join(dirpath, "cases.jsonl"), "w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")


def _naive_pair_sums(cap, stream):
    soft = defaultdict(lambda: np.zeros(2)); hard = defaultdict(float); glob = defaultdict(lambda: np.zeros(2))
    La, T, S = cap["attn"].shape
    for i in range(La):
        L = int(cap["layers"][i])
        units = []
        if stream == "At":
            for t in range(T):
                if cap["a_of_t"][t]:
                    units.append((t, cap["attn"][i, t, cap["a_of_t"][t]].sum()))
        else:
            for w in cap["words"]:
                if w["class"] == stream:
                    for t in range(T):
                        units.append((t, cap["attn"][i, t, w["cols"]].sum()))
        for t, c in units:
            s = cap["s"][i, t]
            if s <= 0:
                continue
            glob[L] += (c, s)
            for e, wt in zip(cap["ridx"][i, t], cap["rw"][i, t]):
                if e < 0:
                    continue
                hard[(L, int(e))] += 1
                if wt > 0:
                    soft[(L, int(e))] += (wt * c, wt * s)
    return soft, hard, glob


def selftest():
    import tempfile
    d = tempfile.mkdtemp(prefix="rc_selftest_")
    _synthetic(d)
    caps = list(iter_caps(d))
    ok = True
    for st in ("At", "direct", "omission"):
        a = pair_sums(caps[0], st); b = _naive_pair_sums(caps[0], st)
        for k in set(a[0]) | set(b[0]):
            ok &= np.allclose(a[0][k], b[0][k])
        for k in set(a[1]) | set(b[1]):
            ok &= np.isclose(a[1][k], b[1][k])
        for k in set(a[2]) | set(b[2]):
            ok &= np.allclose(a[2][k], b[2][k])
    print("vectorised == naive unit sums:", ok)
    r = run_stream(d)
    print("stream keys:", sorted(r))
    e = run_e9(d, os.path.join(d, "cases.jsonl"))
    print("e9 n =", e["n"], "| E2/case match:", e["cross_run"]["frac_abs_dev_lt_1e-4"],
          "| argmax in counterpart:", round(e["frac_argmax_in_counterpart"], 3))
    # with no cross-run deviation the two survivor estimates coincide and
    # removal + survivor reproduces the case drop exactly
    ident_ok = (abs(e["survivor_A"]["median"] - e["survivor_B"]["median"]) < 1e-9
                and e["cross_run"]["frac_abs_dev_lt_1e-4"] == 1.0 and e["n"] == 60)
    argmax_ok = e["frac_argmax_in_counterpart"] > 0.95       # planted: row 2 binds word 0
    # legacy path: strip src_word_id and recover it through a feature table
    import csv as _csv
    leg = tempfile.mkdtemp(prefix="rc_legacy_")
    feats = os.path.join(leg, "features.csv")
    with open(feats, "w", newline="") as fh:
        wr = _csv.writer(fh); wr.writerow(["pair_id", "src_word_id", "attention_feat"])
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".npz"):
                continue
            cap = load_capture(os.path.join(d, fn))
            z = dict(np.load(os.path.join(d, fn), allow_pickle=False))
            z["tracked_words"] = np.str_(json.dumps([{"class": w["class"], "cols": w["cols"]} for w in cap["words"]]))
            np.savez_compressed(os.path.join(leg, fn), **z)
            for w in cap["words"]:
                wr.writerow([cap["pair_id"], w["src_word_id"], readout(cap, w["cols"])[0]])
    e2 = run_e9(leg, os.path.join(d, "cases.jsonl"), feats)
    legacy_ok = e2["n"] == 60 and abs(e2["removal"]["median"] - e["removal"]["median"]) < 1e-12
    print("decomposition identity holds:", ident_ok, "| planted argmax recovered:", argmax_ok,
          "| legacy id recovery:", legacy_ok)
    return bool(ok and ident_ok and argmax_ok and legacy_ok)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("stream"); a.add_argument("--captures", required=True); a.add_argument("--out")
    b = sub.add_parser("e9"); b.add_argument("--captures", required=True); b.add_argument("--cases", required=True)
    b.add_argument("--features", help="tables/<model>/lexical_features.csv; needed for legacy captures "
                                      "whose tracked_words carry no src_word_id")
    b.add_argument("--out")
    sub.add_parser("selftest")
    args = ap.parse_args()
    if args.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    res = (run_stream(args.captures) if args.cmd == "stream"
           else run_e9(args.captures, args.cases, args.features))
    txt = json.dumps(res, indent=1)
    print(txt)
    if args.out:
        with open(args.out, "w") as f:
            f.write(txt)


if __name__ == "__main__":
    main()
