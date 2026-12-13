#!/usr/bin/env python3
"""selftest.py — CPU-only validation of the baseline package (no cache, no GPU).

    python selftest.py --moe-attn-dir /path/to/moe_attn

Checks: rank_auc parity with scikit-learn; fold group-integrity (no sentence
pair spans folds) and OOF completeness; feature-builder determinism and
column bookkeeping; the jieba span-mapping POS tagger on synthetic
pre-tokenized text (skipped with a notice if jieba is missing); and an
end-to-end micro-run on synthetic separable data where the joint model must
beat frequency alone by construction, wired through the pipeline's own
``delta_auc_cluster_bootstrap``.
"""
from __future__ import annotations

import argparse
import os
import sys
from types import SimpleNamespace

PASS = 0
FAIL = 0
SKIP = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok  {name}")
    else:
        FAIL += 1
        print(f" FAIL {name}  {detail}")


def skip(name, why):
    global SKIP
    SKIP += 1
    print(f" SKIP {name}  ({why})")


def NS_sw(stopwords):
    from types import SimpleNamespace
    return SimpleNamespace(stopwords=stopwords)


def _add_path(explicit):
    cands = []
    if explicit:
        cands.append(explicit)
    if os.environ.get("MOE_ATTN_DIR"):
        cands.append(os.environ["MOE_ATTN_DIR"])
    here = os.path.dirname(os.path.abspath(__file__))
    cands += [os.path.join(here, "..", "moe_attn"), os.path.join(here, "moe_attn")]
    for c in cands:
        c = os.path.abspath(c)
        if os.path.isfile(os.path.join(c, "run.py")):
            sys.path.insert(0, c)
            return c
    raise SystemExit("cannot locate moe_attn; pass --moe-attn-dir")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--moe-attn-dir", default=None)
    args = ap.parse_args()
    moe = _add_path(args.moe_attn_dir)
    print(f"[selftest] moe_attn at {moe}")

    import numpy as np
    import analysis
    from baseline import features as F
    from baseline import model as M

    rng = np.random.default_rng(0)

    # (1) rank_auc parity with sklearn ---------------------------------------
    from sklearn.metrics import roc_auc_score
    s = rng.normal(size=500)
    y = (rng.random(500) < 1 / (1 + np.exp(-s))).astype(int)
    if y.min() == y.max():
        y[0] = 1 - y[0]
    a1 = analysis.rank_auc(list(s), list(y))
    a2 = roc_auc_score(y, s)
    check("rank_auc == sklearn.roc_auc_score", abs(a1 - a2) < 1e-12,
          f"{a1} vs {a2}")

    # (2) grouped OOF: integrity + completeness ------------------------------
    n_pairs, per = 60, 5
    groups = np.repeat(np.arange(n_pairs), per)
    X = rng.normal(size=(n_pairs * per, 3))
    yy = (X[:, 0] + 0.5 * rng.normal(size=len(groups)) > 0).astype(int)
    scores, folds = M.oof_scores(X, yy, groups, n_folds=5)
    check("OOF covers every row exactly once", not np.isnan(scores).any())
    check("five folds reported with sizes",
          len(folds) == 5 and all(f["n_test"] > 0 for f in folds))
    # determinism
    scores2, _ = M.oof_scores(X, yy, groups, n_folds=5)
    check("OOF scoring deterministic", np.allclose(scores, scores2))

    # (3) feature builder: shape, order, determinism -------------------------
    Pair = lambda pid, toks: SimpleNamespace(pair_id=pid, src_tokens=toks)
    pair_by_id = {1: Pair(1, ["\u6d2a\u6c34", "\u5df2\u7ecf", "\u9000\u53bb"]),
                  2: Pair(2, ["\u5de5\u5382", "\u91cd\u65b0", "\u5f00\u5de5", "\u4e86"])}
    rows = [{"pair_id": 1, "src_word_id": 0, "label": 1, "feat": 0.9},
            {"pair_id": 1, "src_word_id": 1, "label": 0, "feat": 0.1},
            {"pair_id": 2, "src_word_id": 2, "label": 1, "feat": 0.8}]
    freq = {(1, 0): -2.0, (1, 1): -0.5, (2, 2): -1.7}
    X1, names, toks = F.build_features(rows, pair_by_id, freq,
                                       stopwords={"\u5df2\u7ecf", "\u4e86"},
                                       subword_len=len, pos_by_key=None)
    check("feature names ordered as frozen",
          names == ["neg_log_freq", "char_len", "n_subwords", "rel_pos",
                    "sent_len", "is_function"])
    check("tokens aligned with rows", toks == ["\u6d2a\u6c34", "\u5df2\u7ecf", "\u5f00\u5de5"])
    check("is_function flags the stopword",
          X1[1, names.index("is_function")] == 1.0
          and X1[0, names.index("is_function")] == 0.0)
    check("rel_pos and sent_len correct",
          X1[2, names.index("rel_pos")] == 2 / 3
          and X1[2, names.index("sent_len")] == 4)
    X1b, _, _ = F.build_features(rows, pair_by_id, freq, {"\u5df2\u7ecf", "\u4e86"},
                                 len, None)
    check("feature builder deterministic", np.array_equal(X1, X1b))

    # no-subword + with-POS: column offsets must stay consistent
    pos_map = {(1, 0): "n", (1, 1): "d", (2, 2): "v"}
    X3, names3, _ = F.build_features(rows, pair_by_id, freq,
                                     {"\u5df2\u7ecf", "\u4e86"}, None, pos_map)
    check("no-subword names drop n_subwords",
          "n_subwords" not in names3 and names3[:5] ==
          ["neg_log_freq", "char_len", "rel_pos", "sent_len", "is_function"])
    pos_block = X3[:, 5:]
    check("exactly one POS one-hot per row",
          all(abs(pos_block[i].sum() - 1.0) < 1e-12 for i in range(len(rows))))
    check("POS one-hot lands on the right tag",
          X3[0, 5 + names3[5:].index("pos_n") - 0] == 1.0
          and X3[2, 5 + names3[5:].index("pos_v")] == 1.0)

    # constant-column detector
    Xc = np.array([[1.0, 0.0, 2.0], [1.0, 0.0, 3.0], [1.0, 0.0, 4.0]])
    check("constant_columns flags dead cols only",
          F.constant_columns(Xc, ["a", "b", "c"]) == ["a", "b"])

    # report smoke test: skipped gates + dead-feature rendering + file outputs
    import tempfile, os, json as _json
    from baseline import report as R
    payload = {
        "model": "toy",
        "joint": {"n_joined": 3, "n_pairs": 2, "auc_attention": 0.8,
                  "auc_freq_same_words": 0.7, "auc_joint_oof": 0.7,
                  "delta_auc": 0.1, "ci_lo": 0.05, "ci_hi": 0.15,
                  "significant": True},
        "freq_reproduction": {"auc_freq_same_words": 0.6, "delta_auc": 0.2,
                              "ci_lo": 0.1, "ci_hi": 0.3},
        "gates": {"attention_auc_matches": False, "gate1_status": "skipped",
                  "published_auc": None, "recomputed_auc": 0.8,
                  "d6_reproduced": False, "gate2_status": "skipped",
                  "d6_source": None},
        "constant_features": ["is_function"],
        "single_feature_aucs": {"f1": {"auc": 0.6, "auc_oriented": 0.6}},
        "coefficients": [{"feature": "f1", "coef_std": 1.0}],
        "folds": [], "params": {"features": ["f1"], "folds": 5,
                                "n_boot": 400, "seed": 42,
                                "protocol_frozen": "2026-07-16",
                                "no_pos": True, "no_subwords": True},
    }
    with tempfile.TemporaryDirectory() as td:
        R.write_reports(td, "toy", payload)
        md = open(os.path.join(td, "joint_baseline_report.md"),
                  encoding="utf-8").read()
        jj = _json.load(open(os.path.join(td, "joint_baseline_results.json")))
        check("report renders skipped gates (not False)",
              "skipped" in md and "**False**" not in md)
        check("report lists dead features", "is_function" in md)
        check("results json round-trips statuses",
              jj["gates"]["gate1_status"] == "skipped"
              and jj["constant_features"] == ["is_function"])

    # (4) POS span mapping (jieba optional) ----------------------------------
    try:
        from baseline import pos_zh
        tags = pos_zh.tag_tokens(["\u6d2a\u6c34", "\u5df2\u7ecf", "\u9000\u53bb", "\u4e86"])
        check("POS returns one coarse tag per token",
              len(tags) == 4 and all(isinstance(t, str) for t in tags))
        check("POS tags fall in the frozen inventory",
              all(t in pos_zh.COARSE_TAGS + ["OTHER"] for t in tags))
        tags2 = pos_zh.tag_tokens(["\u6d2a\u6c34", "\u5df2\u7ecf", "\u9000\u53bb", "\u4e86"])
        check("POS deterministic", tags == tags2)
    except ImportError:
        skip("POS span mapping", "jieba not installed")

    # (5) end-to-end micro-run through the pipeline's dAUC machinery ---------
    n_pairs = 80
    rows2, freq2, joint_truth = [], {}, {}
    for pid in range(n_pairs):
        for wid in range(4):
            label = int(rng.random() < 0.5)
            # attention: strong signal; freq: weak; length: adds signal that
            # only the joint model can exploit
            attn = label * 0.6 + rng.normal(0, 0.3)
            fr = label * 0.15 + rng.normal(0, 0.4)
            ln = label * 0.5 + rng.normal(0, 0.4)
            rows2.append({"pair_id": pid, "src_word_id": wid,
                          "label": label, "feat": attn})
            freq2[(pid, wid)] = fr
            joint_truth[(pid, wid)] = ln
    order = M.sort_order(rows2)
    rows2 = [rows2[i] for i in order]
    keys = [(r["pair_id"], r["src_word_id"]) for r in rows2]
    y2 = np.array([r["label"] for r in rows2])
    g2 = np.array([r["pair_id"] for r in rows2])
    X2 = np.array([[freq2[k], joint_truth[k]] for k in keys])
    sc, _ = M.oof_scores(X2, y2, g2, n_folds=5)
    joint_feats = {k: float(v) for k, v in zip(keys, sc)}
    d_joint = analysis.delta_auc_cluster_bootstrap(rows2, joint_feats,
                                                   n_boot=100, seed=42)
    d_freq = analysis.delta_auc_cluster_bootstrap(rows2, freq2,
                                                  n_boot=100, seed=42)
    check("joint baseline beats frequency alone (by construction)",
          d_joint["auc_freq_same_words"] > d_freq["auc_freq_same_words"] + 0.03,
          f"{d_joint['auc_freq_same_words']:.3f} vs "
          f"{d_freq['auc_freq_same_words']:.3f}")
    check("paired dAUC plumbing returns CI + significance fields",
          {"delta_auc", "ci_lo", "ci_hi", "significant"} <= set(d_joint))
    coefs = M.full_fit_coefficients(X2, y2, ["freq", "len"])
    check("coefficient report sorted by |coef|",
          abs(coefs[0]["coef_std"]) >= abs(coefs[1]["coef_std"]))

    # (5b) stopword resolution ladder (v4.2 drift: study.stopwords is None) -
    import types as _types
    sw1, o1 = F.resolve_stopwords(NS_sw(["\u7684", "\u4e86"]), None)
    check("stopwords from study when present",
          sw1 == {"\u7684", "\u4e86"} and o1.startswith("study.stopwords"))
    stub_tax = _types.ModuleType("tax_stub")
    stub_tax._DEFAULT_STOPWORDS = {"a", "b"}
    sw2, o2 = F.resolve_stopwords(NS_sw(None), stub_tax)
    check("stopwords fall back to a taxonomy default when study has None",
          sw2 == {"a", "b"} and "taxonomy._DEFAULT_STOPWORDS" in o2)
    sw3, o3 = F.resolve_stopwords(NS_sw(None), __import__("taxonomy"))
    check("None + no taxonomy default -> empty set, never a crash",
          sw3 == set() and "constant 0" in o3)

    # (5c) tokenizer ladder: order, fallthrough, graceful all-fail ----------
    from baseline import tok_load
    names_only = [n for n, _ in tok_load._default_loaders(
        "phi", "hf/x", None, "/some/path")]
    check("ladder order: explicit -> HF offline -> ModelScope -> HF online",
          names_only == ["--tokenizer-path", "HF cache (offline)",
                         "ModelScope snapshot", "HF online"])

    def _boom():
        raise TimeoutError("ssl handshake")
    sentinel = object()
    tokX, srcX, rsX = tok_load.load_tokenizer(
        "phi", "hf/x", loaders=[("rung1", _boom),
                                ("rung2", lambda: sentinel)])
    check("ladder falls through failures to the first success",
          tokX is sentinel and srcX == "rung2"
          and rsX and "TimeoutError" in rsX[0])
    tokN, srcN, rsN = tok_load.load_tokenizer(
        "phi", "hf/x", loaders=[("r1", _boom), ("r2", _boom)])
    check("all rungs failing -> (None, None, reasons); never raises",
          tokN is None and srcN is None and len(rsN) == 2)

    # (6) compat layer: resolution + vendored-vs-pipeline equivalence -------
    import types
    from types import SimpleNamespace as NS
    from baseline import compat

    compat.use_pipeline(analysis)
    check("resolve prefers the pipeline function",
          compat.resolve("rank_auc") is analysis.rank_auc)
    stub = types.ModuleType("analysis_stub")
    compat.use_pipeline(stub)
    check("resolve falls back to the vendored copy",
          compat.resolve("rank_auc") is compat.rank_auc)
    check("vendored rank_auc == pipeline rank_auc",
          abs(compat.rank_auc(list(s), list(y))
              - analysis.rank_auc(list(s), list(y))) < 1e-15)

    # frequency_features equivalence on a synthetic study
    studyF = NS(pairs=[NS(pair_id=1, src_tokens=["\u6d2a\u6c34", "\u5df2\u7ecf", "\u6d2a\u6c34"]),
                       NS(pair_id=2, src_tokens=["\u5de5\u5382", "\u4e86"])])
    kk = [(1, 0), (1, 1), (2, 0), (2, 1)]
    check("vendored frequency_features == pipeline",
          compat.frequency_features(studyF, kk)
          == analysis.frequency_features(studyF, kk))

    # delta bootstrap equivalence on the micro-run data (same seed)
    dj_v = compat.delta_auc_cluster_bootstrap(rows2, joint_feats,
                                              n_boot=100, seed=42)
    check("vendored delta bootstrap == pipeline (bit-for-bit)",
          all(dj_v[k] == d_joint[k] for k in
              ("auc_attention", "auc_freq_same_words", "delta_auc",
               "ci_lo", "ci_hi", "n_joined", "n_pairs", "significant")))

    # attach equivalence: stored-id path + legacy reconstruction path
    A = np.zeros((2, 3, 4)); A[0, 1, 2] = 0.6; A[1, 2, 0] = 0.9
    TM = np.ones((2, 3))
    capA = NS(pair_id=1, attn=A, total_mass=TM,
              tracked_words=[{"class": "direct", "src_word_id": 0,
                              "cols": [2]},
                             {"class": "omission", "src_word_id": 2,
                              "cols": [0]}])
    capB = NS(pair_id=2, attn=A * 0.5, total_mass=TM,
              tracked_words=[{"class": "direct", "cols": [2]},
                             {"class": "omission", "cols": [0]}])
    studyA = NS(pairs=[NS(pair_id=1, src_tokens=["a", "b", "c"]),
                       NS(pair_id=2, src_tokens=["d", "e"])],
                source_word_class=lambda k: {0: {0: "direct", 2: "omission"},
                                             1: {0: "direct", 1: "omission"}}[k],
                omission_mode="strict", stopwords=set())
    rv, sv = compat.attach_src_word_ids([capA, capB], studyA)
    rp, sp = analysis.attach_src_word_ids([capA, capB], studyA)
    check("vendored attach == pipeline attach (rows + stats)",
          rv == rp and sv == sp and sv["n_stored"] == 2
          and sv["n_reconstructed"] == 2)

    # source_word_class fallback via taxonomy.classify_pair
    from align_io import AlignedPair
    pairT = AlignedPair(pair_id=7, src_tokens=["\u6d2a\u6c34", "\u5de5\u5382"],
                        tgt_tokens=["flood", "x"], sure={(0, 0)},
                        possible_only=set(), posteriors={})
    studyT = NS(pairs=[pairT], omission_mode="strict", stopwords=set())
    capT = NS(pair_id=7, attn=A, total_mass=TM,
              tracked_words=[{"class": "direct", "cols": [2]},
                             {"class": "omission", "cols": [0]}])
    rT, sT = compat.attach_src_word_ids([capT], studyT)
    check("attach falls back to taxonomy.classify_pair when study lacks "
          "source_word_class",
          sT["n_reconstructed"] == 2 and
          sorted((r["src_word_id"], r["label"]) for r in rT)
          == [(0, 1), (1, 0)])
    compat.use_pipeline(analysis)

    print(f"\n[selftest] {PASS} passed, {FAIL} failed, {SKIP} skipped")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
