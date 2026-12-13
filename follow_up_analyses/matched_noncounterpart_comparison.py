#!/usr/bin/env python3
"""Matched-pool cross-form check on the E2 captures (numpy only, CPU, no model runs).

Streams per (layer, expert) cell; soft routing weights (paper's primary), sink-aware s(t):
  At  counterpart rows: unit per target row t with gold A(t); c = sum_{j in A(t)} a[t,j]   (Eqs. 1-2)
  D   source-anchored 1:1: unit per (1:1 word w, every target row t)                       (Table 4)
  NC  D without the counterpart rows of w: unit per (1:1 word w, row t not aligned to w)    (matched)
  O   source-anchored 1:0: unit per (1:0 word u, every target row t)                       (Table 4)
NC and O therefore both measure attention to a source word from non-counterpart target tokens.

Reports
  * reproduction of Table 4 (rho D vs O) and of the counterpart check (rho At vs O)
  * rho(NC, O): the shared, general source-attention tendency, with pair-bootstrap CI
  * disengagement contrast: top 25% of cells by counterpart lift (At);
      gap_top = mean(Lift_O - Lift_NC) over top cells, gap_rest over the other cells,
      DiD = gap_top - gap_rest; pair-cluster bootstrap 95% CIs (n=400, seed 42, top set fixed)
  * split-half: select the top cells on one random half of the pairs, measure the gaps on
      the other half (both directions, 100 random splits)
"""
import json, os, sys
import numpy as np

MIN_COUNT, N_BOOT, SEED, Q, N_SPLIT = 20, 400, 42, 75, 100
STREAMS = ("At", "D", "NC", "O")


def caps(d):
    fs = sorted((f for f in os.listdir(d) if f.startswith("pair_") and f.endswith(".npz")),
                key=lambda s: int("".join(ch for ch in s if ch.isdigit())))
    for f in fs:
        z = np.load(os.path.join(d, f), allow_pickle=False)
        yield dict(layers=z["analysable_layers"].astype(int), attn=z["attn"].astype(np.float64),
                   s=z["total_mass"].astype(np.float64), ridx=z["router_idx"].astype(np.int64),
                   rw=z["router_w"].astype(np.float64), a_of_t=json.loads(str(z["a_of_t"])),
                   words=json.loads(str(z["tracked_words"])), E=int(z["n_experts"]))


def row_values(cap, i):
    """Per stream: (c_t [T], m_t [T]) at analysable-layer index i."""
    A = cap["attn"][i]; T = A.shape[0]
    out = {}
    rows = np.array([1.0 if cap["a_of_t"][t] else 0.0 for t in range(T)])
    cAt = np.array([A[t, cap["a_of_t"][t]].sum() if cap["a_of_t"][t] else 0.0 for t in range(T)])
    out["At"] = (cAt, rows)
    for cls, key in (("direct", "D"), ("omission", "O")):
        c = np.zeros(T); m = np.zeros(T)
        for w in cap["words"]:
            if w["class"] == cls:
                c += A[:, w["cols"]].sum(axis=-1); m += 1.0
        out[key] = (c, m)
    c = np.zeros(T); m = np.zeros(T)
    for w in cap["words"]:
        if w["class"] != "direct":
            continue
        cols = set(w["cols"])
        keep = np.array([0.0 if cols & set(cap["a_of_t"][t]) else 1.0 for t in range(T)])
        c += keep * A[:, w["cols"]].sum(axis=-1); m += keep
    out["NC"] = (c, m)
    return out


def accumulate(cap, nL_index, E, sink):
    """Yield per stream: soft num/den over flat cell ids, hard counts, global num/den per layer."""
    res = {}
    for st in STREAMS:
        res[st] = dict(cell=[], num=[], den=[], hard=[], gl=[], gn=[], gd=[])
    for i, L in enumerate(cap["layers"]):
        li = nL_index[L]; s = cap["s"][i]
        rv = row_values(cap, i)
        for st, (c, m) in rv.items():
            live = (s > 0) & (m > 0)
            if not live.any():
                continue
            r = res[st]
            r["gl"].append(li); r["gn"].append(c[live].sum()); r["gd"].append((s[live] * m[live]).sum())
            ridx = cap["ridx"][i][live]; rw = cap["rw"][i][live]
            cl, sl, ml = c[live], s[live], m[live]
            valid = ridx >= 0
            flat = li * E + ridx
            # hard: top-k membership counts (units)
            r["hard"].append((flat[valid], np.broadcast_to(ml[:, None], ridx.shape)[valid]))
            pos = valid & (rw > 0)
            r["cell"].append(flat[pos])
            r["num"].append((rw * cl[:, None])[pos])
            r["den"].append((rw * (sl * ml)[:, None])[pos])
    return res


def main(cap_dir, out_path):
    allc = list(caps(cap_dir))
    P = len(allc); E = allc[0]["E"]
    layers = sorted({int(L) for c in allc for L in c["layers"]})
    nL_index = {L: j for j, L in enumerate(layers)}; nL = len(layers); NC_ = nL * E
    hard = {st: np.zeros(NC_) for st in STREAMS}
    per_pair = []
    for cap in allc:
        acc = accumulate(cap, nL_index, E, None)
        pp = {}
        for st, r in acc.items():
            for f, w in r["hard"]:
                np.add.at(hard[st], f, w)
            cell = np.concatenate(r["cell"]) if r["cell"] else np.zeros(0, int)
            num = np.concatenate(r["num"]) if r["num"] else np.zeros(0)
            den = np.concatenate(r["den"]) if r["den"] else np.zeros(0)
            gl = np.array(r["gl"], int); gn = np.array(r["gn"]); gd = np.array(r["gd"])
            pp[st] = (cell, num, den, gl, gn, gd)
        per_pair.append(pp)
    del allc
    elig = np.ones(NC_, bool)
    for st in STREAMS:
        elig &= hard[st] >= MIN_COUNT
    cells = np.nonzero(elig)[0]; J = len(cells)
    col = -np.ones(NC_, int); col[cells] = np.arange(J)
    lay_of = cells // E
    M = {st: (np.zeros((P, J)), np.zeros((P, J)), np.zeros((P, nL)), np.zeros((P, nL))) for st in STREAMS}
    for p, pp in enumerate(per_pair):
        for st, (cell, num, den, gl, gn, gd) in pp.items():
            NUM, DEN, GN, GD = M[st]
            j = col[cell]; k = j >= 0
            np.add.at(NUM[p], j[k], num[k]); np.add.at(DEN[p], j[k], den[k])
            np.add.at(GN[p], gl, gn); np.add.at(GD[p], gl, gd)
    del per_pair

    def lifts(w):
        out = {}
        with np.errstate(invalid="ignore", divide="ignore"):
            for st, (NUM, DEN, GN, GD) in M.items():
                g = (w @ GN) / (w @ GD)
                out[st] = ((w @ NUM) / (w @ DEN)) / g[lay_of]
        return out

    def rank(a):
        o = np.argsort(a, kind="mergesort"); r = np.empty(len(a)); r[o] = np.arange(len(a)); return r

    def rho(x, y):
        k = np.isfinite(x) & np.isfinite(y)
        return float(np.corrcoef(rank(x[k]), rank(y[k]))[0, 1])

    def gaps(Lf, top):
        g = Lf["O"] - Lf["NC"]
        gt, gr = np.nanmean(g[top]), np.nanmean(g[~top])
        return gt, gr, gt - gr, float(np.nanmean(g[top] < 0))

    ones = np.ones(P)
    Lf = lifts(ones)
    top = Lf["At"] >= np.percentile(Lf["At"], Q)
    gt, gr, did, frac = gaps(Lf, top)
    res = dict(n_pairs=P, n_cells=int(J), n_top=int(top.sum()),
               rho_D_O_table4_measure=rho(Lf["D"], Lf["O"]),
               rho_At_O_counterpart_check=rho(Lf["At"], Lf["O"]),
               rho_NC_O_matched=rho(Lf["NC"], Lf["O"]),
               rho_At_NC=rho(Lf["At"], Lf["NC"]),
               rho_At_gap_matchedP1=rho(Lf["At"], Lf["O"] - Lf["NC"]),
               top_mean_lift_O=float(np.nanmean(Lf["O"][top])), top_mean_lift_NC=float(np.nanmean(Lf["NC"][top])),
               rest_mean_lift_O=float(np.nanmean(Lf["O"][~top])), rest_mean_lift_NC=float(np.nanmean(Lf["NC"][~top])),
               gap_top=gt, gap_rest=gr, DiD=did, frac_top_O_below_NC=frac)
    # top-quartile co-membership (share of one top-25% set that is also in another; chance = 0.25)
    def topq(x):
        return x >= np.percentile(x, Q)
    tD, tO, tNC = topq(Lf["D"]), topq(Lf["O"]), topq(Lf["NC"])
    share = lambda a, b: float((a & b).sum() / a.sum())
    res["comembership_top_quartile"] = dict(
        chance=0.25,
        table4_measure_D_vs_O=share(tD, tO),        # Table 4's all-token 1:1 lift vs 1:0 lift
        shared_matched_NC_vs_O=share(tNC, tO),      # both forms on non-counterpart tokens
        counterpart_cells_At_vs_O=share(top, tO))   # strongest counterpart-attention cells vs 1:0
    # pair-cluster bootstrap, top set fixed
    rng = np.random.default_rng(SEED)
    B = {k: [] for k in ("rho_At_gap_matchedP1", "rho_NC_O_matched", "rho_D_O_table4_measure", "gap_top", "gap_rest", "DiD")}
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(0, P, size=P), minlength=P).astype(float)
        Lb = lifts(w)
        a, b, c, _f = gaps(Lb, top)
        B["gap_top"].append(a); B["gap_rest"].append(b); B["DiD"].append(c)
        B["rho_At_gap_matchedP1"].append(rho(Lb["At"], Lb["O"] - Lb["NC"]))
        B["rho_NC_O_matched"].append(rho(Lb["NC"], Lb["O"])); B["rho_D_O_table4_measure"].append(rho(Lb["D"], Lb["O"]))
    res["ci95"] = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in B.items()}
    # split-half: select on one half, measure on the other
    rng = np.random.default_rng(SEED + 1)
    sh = {"gap_top": [], "gap_rest": [], "DiD": []}
    for _ in range(N_SPLIT):
        perm = rng.permutation(P); h = np.zeros(P); h[perm[: P // 2]] = 1.0
        for wa, wb in ((h, 1 - h), (1 - h, h)):
            La_, Lb_ = lifts(wa), lifts(wb)
            fin = np.isfinite(La_["At"])
            t = np.zeros(J, bool); t[fin] = La_["At"][fin] >= np.percentile(La_["At"][fin], Q)
            a, b, c, _f = gaps(Lb_, t)
            sh["gap_top"].append(a); sh["gap_rest"].append(b); sh["DiD"].append(c)
    res["split_half"] = {k: dict(mean=float(np.nanmean(v)), p2_5=float(np.nanpercentile(v, 2.5)),
                                 p97_5=float(np.nanpercentile(v, 97.5)), frac_below_0=float(np.mean(np.array(v) < 0)))
                         for k, v in sh.items()}
    res["n_splits_x2"] = 2 * N_SPLIT
    json.dump(res, open(out_path, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
