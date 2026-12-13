#!/usr/bin/env python3
"""Follow-up analysis (§4.2): point estimates on the common four-stream eligible cell set
(>=20 units in At, D, NC, O): share of the top 25% of cells by pooled 1:1 lift (D) whose 1:0 lift (O)
is >= 1, plus mean O over those cells, with a pair-cluster bootstrap CI (n=400, seed 42, top set fixed).
Reuses matched_noncounterpart_comparison accumulation code unchanged."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matched_noncounterpart_comparison as W

def main(cap_dir, out_path):
    allc = list(W.caps(cap_dir))
    P = len(allc); E = allc[0]["E"]
    layers = sorted({int(L) for c in allc for L in c["layers"]})
    nL_index = {L: j for j, L in enumerate(layers)}; nL = len(layers); NC_ = nL * E
    hard = {st: np.zeros(NC_) for st in W.STREAMS}
    per_pair = []
    for cap in allc:
        acc = W.accumulate(cap, nL_index, E, None)
        pp = {}
        for st, r in acc.items():
            for f, w in r["hard"]:
                np.add.at(hard[st], f, w)
            cell = np.concatenate(r["cell"]) if r["cell"] else np.zeros(0, int)
            num = np.concatenate(r["num"]) if r["num"] else np.zeros(0)
            den = np.concatenate(r["den"]) if r["den"] else np.zeros(0)
            pp[st] = (cell, num, den, np.array(r["gl"], int), np.array(r["gn"]), np.array(r["gd"]))
        per_pair.append(pp)
    del allc
    elig = np.ones(NC_, bool)
    for st in W.STREAMS:
        elig &= hard[st] >= W.MIN_COUNT
    cells = np.nonzero(elig)[0]; J = len(cells)
    col = -np.ones(NC_, int); col[cells] = np.arange(J); lay_of = cells // E
    M = {st: (np.zeros((P, J)), np.zeros((P, J)), np.zeros((P, nL)), np.zeros((P, nL))) for st in W.STREAMS}
    for p, pp in enumerate(per_pair):
        for st, (cell, num, den, gl, gn, gd) in pp.items():
            NUM, DEN, GN, GD = M[st]
            j = col[cell]; k = j >= 0
            np.add.at(NUM[p], j[k], num[k]); np.add.at(DEN[p], j[k], den[k])
            np.add.at(GN[p], gl, gn); np.add.at(GD[p], gl, gd)

    def lifts(w):
        out = {}
        with np.errstate(invalid="ignore", divide="ignore"):
            for st, (NUM, DEN, GN, GD) in M.items():
                g = (w @ GN) / (w @ GD)
                out[st] = ((w @ NUM) / (w @ DEN)) / g[lay_of]
        return out
    Lf = lifts(np.ones(P))
    topD = Lf["D"] >= np.percentile(Lf["D"], W.Q)
    res = dict(n_cells=int(J), n_topD=int(topD.sum()),
               frac_topD_O_ge1=float(np.mean(Lf["O"][topD] >= 1)),
               mean_O_topD=float(np.nanmean(Lf["O"][topD])))
    rng = np.random.default_rng(W.SEED); bo = []
    for _ in range(W.N_BOOT):
        w = np.bincount(rng.integers(0, P, size=P), minlength=P).astype(float)
        bo.append(np.nanmean(lifts(w)["O"][topD]))
    res["mean_O_topD_ci95"] = [float(np.nanpercentile(bo, 2.5)), float(np.nanpercentile(bo, 97.5))]
    json.dump(res, open(out_path, "w"), indent=1); print(json.dumps(res))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
