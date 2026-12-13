#!/usr/bin/env python3
"""run_baseline.py — joint lexical baseline for E8 (CPU, reads the E2 cache).

Builds the exact D6 per-word population from the capture cache, attaches the
seven lexical features of FROZEN_PROTOCOL.md, scores a no-tuning logistic
regression out-of-fold (folds grouped by sentence pair), and reports the
paired ΔAUC(attention − joint) through the pipeline's own cluster-bootstrap.
Consistency gates reproduce the published attention AUC and the D6 frequency
ΔAUC before anything else is trusted.

Example:
    python run_baseline.py --model gptoss \
        --align-dir /data/TsinghuaAlignmentEvalSet --output-dir outputs \
        --moe-attn-dir /work/moe_attn --model-cache-dir /hf_cache
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace


def _add_moe_attn_to_path(explicit):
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
    raise SystemExit("cannot locate the moe_attn package; pass --moe-attn-dir")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--moe-attn-dir", default=None)
    ap.add_argument("--output-dir", default="outputs",
                    help="the outputs dir holding captures/<model>/*.npz")
    ap.add_argument("--published-dir", default=None,
                    help="outputs tree holding the PUBLISHED gate references "
                         "(downstream.json / delta_auc.json) when they live "
                         "in a different checkout; default: --output-dir")
    ap.add_argument("--align-dir", default=None)
    ap.add_argument("--dataset-version", choices=["auto", "v1", "v2"], default="auto")
    ap.add_argument("--omission-mode", choices=["strict", "relaxed"], default="strict")
    ap.add_argument("--target-n", type=int, default=1500)
    ap.add_argument("--model-cache-dir", default=None,
                    help="HF cache for the tokenizer (subword-count feature)")
    ap.add_argument("--tokenizer-path", default=None,
                    help="explicit local tokenizer directory (skips all "
                         "network resolution for n_subwords)")
    ap.add_argument("--no-pos", action="store_true")
    ap.add_argument("--no-subwords", action="store_true")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=400)
    args = ap.parse_args()

    moe_dir = _add_moe_attn_to_path(args.moe_attn_dir)
    if args.folds != 5 or args.n_boot != 400:
        print(f"[baseline] WARNING: --folds={args.folds} --n-boot={args.n_boot} "
              f"deviates from FROZEN_PROTOCOL.md (5 / 400); the deviation is "
              f"recorded in params and must be reported as such.")

    from config import Config
    from common import get_logger
    import run as pipeline
    import analysis
    import cache_io
    import taxonomy
    import numpy as np
    from baseline import features as F
    from baseline import model as M
    from baseline import report as R
    from baseline.progress import Progress

    os.makedirs(args.output_dir, exist_ok=True)
    logger = get_logger("baseline",
                        os.path.join(args.output_dir, "baseline_run.log"))
    logger.info(f"[baseline] moe_attn at {moe_dir}")

    # Deployed checkouts can predate the D6 helpers (observed: moe_attn_v10
    # lacks analysis.attach_src_word_ids). Resolve pipeline-first with
    # verbatim vendored fallbacks; the gates arbitrate correctness either way.
    from baseline import compat
    compat.use_pipeline(analysis)
    attach_src_word_ids = compat.resolve("attach_src_word_ids", logger)
    rank_auc = compat.resolve("rank_auc", logger)
    frequency_features = compat.resolve("frequency_features", logger)
    delta_auc_cluster_bootstrap = compat.resolve("delta_auc_cluster_bootstrap",
                                                 logger)

    base = Config(output_dir=args.output_dir,
                  dataset_version=args.dataset_version,
                  omission_mode=args.omission_mode, target_n=args.target_n,
                  model_cache_dir=args.model_cache_dir)
    if args.align_dir is not None:
        base = replace(base, align_dir=args.align_dir)
    cfg = replace(base, model_key=args.model)

    # ---- study (CPU; data only) --------------------------------------------
    study = pipeline.stage_e0_prepare(cfg, logger)
    pair_by_id = {p.pair_id: p for p in study.pairs}

    # ---- stream the capture cache into per-word rows -----------------------
    cap_dir = os.path.join(args.output_dir, "captures", cfg.model_key)
    n_files = sum(1 for fn in os.listdir(cap_dir) if fn.endswith(".npz")) \
        if os.path.isdir(cap_dir) else 0
    if n_files == 0:
        raise SystemExit(f"no captures under {cap_dir} — run the pipeline's "
                         f"E2 first (the baseline reads its cache).")
    prog = Progress(total=n_files, label=f"[load:{cfg.model_key}]")
    # same ordering as cache_io.iter_captures, listed here so a corrupt file
    # can be reported BY NAME instead of a bare numpy traceback
    fns = sorted((fn for fn in os.listdir(cap_dir) if fn.endswith(".npz")),
                 key=lambda s: int("".join(c for c in s if c.isdigit()) or 0))

    def _stream():
        for i, fn in enumerate(fns, 1):
            try:
                cap = cache_io.load_capture(os.path.join(cap_dir, fn))
            except Exception:
                logger.error(f"[baseline] failed to load capture {fn} "
                             f"(file {i}/{len(fns)}) — cache corrupt?")
                raise
            prog.update(i)
            yield cap                      # attach_src_word_ids is single-pass

    rows, rec = attach_src_word_ids(_stream(), study)
    prog.finish()
    logger.info(f"[baseline] {len(rows)} words "
                f"({rec.get('n_stored', 0)} stored ids, "
                f"{rec.get('n_reconstructed', 0)} reconstructed).")

    order = M.sort_order(rows)
    rows = [rows[i] for i in order]
    keys = [(r["pair_id"], r["src_word_id"]) for r in rows]
    y = np.array([r["label"] for r in rows], int)
    groups = np.array([r["pair_id"] for r in rows], int)
    attn_feat = [float(r["feat"]) for r in rows]

    # ---- gate 1: attention AUC must reproduce downstream.json --------------
    auc_attn = rank_auc(attn_feat, list(y))
    pub_dir = args.published_dir or args.output_dir
    ds_path = os.path.join(pub_dir, "tables", cfg.model_key,
                           "downstream.json")
    published = json.load(open(ds_path))["auc_direct_vs_omission"] \
        if os.path.exists(ds_path) else None
    gate_attn = (published is not None and abs(auc_attn - published) < 1e-9)
    gate1_status = ("skipped" if published is None
                    else "ok" if gate_attn else "failed")
    if published is None:
        logger.warning("[baseline] downstream.json missing — gate 1 skipped.")
    elif not gate_attn:
        logger.warning(f"[baseline] GATE 1 FAILED: attention AUC {auc_attn:.6f} "
                       f"!= published {published:.6f} — cache/flags differ "
                       f"from the published run; results are not comparable.")
    else:
        logger.info(f"[baseline] gate 1 ok: attention AUC {auc_attn:.4f} "
                    f"reproduces downstream.json.")

    # ---- frequency scores + gate 2 (D6 reproduction) -----------------------
    freq_feats = frequency_features(study, keys)
    d_freq = delta_auc_cluster_bootstrap(rows, freq_feats,
                                         n_boot=args.n_boot, seed=42)
    # published D6: the deployed pipeline writes tables/<m>/delta_auc.json;
    # older layouts merged the same fields into downstream.json.
    da_path = os.path.join(pub_dir, "tables", cfg.model_key,
                           "delta_auc.json")
    if os.path.exists(da_path):
        d6_pub = json.load(open(da_path))
    elif os.path.exists(ds_path):
        d6_pub = json.load(open(ds_path))
    else:
        d6_pub = {}
    d6_source = ("delta_auc.json" if os.path.exists(da_path)
                 else "downstream.json" if "delta_auc" in d6_pub else None)
    gate_d6 = ("delta_auc" in d6_pub
               and abs(d_freq["delta_auc"] - d6_pub["delta_auc"]) < 1e-9
               and abs(d_freq["ci_lo"] - d6_pub["ci_lo"]) < 1e-9
               and abs(d_freq["auc_attention"] - d6_pub["auc_attention"]) < 1e-9)
    gate2_status = ("skipped" if d6_source is None
                    else "ok" if gate_d6 else "failed")
    if d_freq.get("n_joined") != len(rows):
        logger.warning(f"[baseline] join dropped rows: n_joined="
                       f"{d_freq.get('n_joined')} != n_rows={len(rows)}")
    logger.info(f"[baseline] gate 2 ({gate2_status}; source={d6_source}): "
                f"freq dAUC {d_freq['delta_auc']:+.3f} "
                f"[{d_freq['ci_lo']:+.3f},{d_freq['ci_hi']:+.3f}]")
    if d6_source is None:
        logger.info("[baseline] hint: no delta_auc.json (or merged fields) "
                    "under the published dir — if the published D6 artifact "
                    "lives in another checkout's outputs tree, rerun with "
                    "--published-dir pointing there to enable gate 2.")

    # ---- lexical features ---------------------------------------------------
    subword_len = None
    tokenizer_source = None
    if not args.no_subwords:
        capf = os.path.join(cap_dir, "capability.json")
        hf_id = json.load(open(capf)).get("hf_id") if os.path.exists(capf) else None
        from baseline import tok_load
        tok, tokenizer_source, reasons = tok_load.load_tokenizer(
            cfg.model_key, hf_id, cache_dir=args.model_cache_dir,
            explicit_path=args.tokenizer_path, logger=logger)
        if tok is None:
            logger.warning("[baseline] tokenizer unavailable on every rung — "
                           "n_subwords DROPPED, run continues. Attempts: "
                           + " | ".join(reasons))
        else:
            def subword_len(w: str) -> int:  # noqa: F811
                try:
                    return len(tok.encode(w, add_special_tokens=False))
                except Exception:
                    return len(w)
            logger.info(f"[baseline] n_subwords tokenizer: {tokenizer_source} "
                        f"({hf_id})")

    pos_by_key = None
    if not args.no_pos:
        from baseline import pos_zh
        n_pairs_pos = len({int(r["pair_id"]) for r in rows})
        progp = Progress(total=n_pairs_pos, label="[pos]")
        pos_by_key = pos_zh.tags_for_rows(
            rows, pair_by_id, progress=lambda k, n: progp.update(k))
        progp.finish("jieba tagging done")

    stopword_set, sw_origin = F.resolve_stopwords(study, taxonomy)
    logger.info(f"[baseline] stopword source: {sw_origin}")
    X, names, tokens = F.build_features(rows, pair_by_id, freq_feats,
                                        stopword_set, subword_len,
                                        pos_by_key)
    logger.info(f"[baseline] feature matrix {X.shape} ({', '.join(names)})")
    const_feats = F.constant_columns(X, names)
    if const_feats:
        logger.warning(f"[baseline] constant (dead) feature column(s) on this "
                       f"population: {', '.join(const_feats)} — kept for "
                       f"protocol fidelity, contribute nothing; expected for "
                       f"is_function under drop_function_words=True.")

    # ---- OOF joint scores + paired dAUC -------------------------------------
    progcv = Progress(total=args.folds, label="[cv]")
    scores, folds = M.oof_scores(X, y, groups, n_folds=args.folds,
                                 progress=lambda k, n: progcv.update(k))
    progcv.finish()
    joint_feats = {k: float(s) for k, s in zip(keys, scores)}
    d_joint = delta_auc_cluster_bootstrap(rows, joint_feats,
                                          n_boot=args.n_boot, seed=42)
    d_joint["auc_joint_oof"] = d_joint["auc_freq_same_words"]  # alias
    if d_joint.get("n_joined") != len(rows):
        logger.warning(f"[baseline] joint join dropped rows: n_joined="
                       f"{d_joint.get('n_joined')} != n_rows={len(rows)}")
    logger.info(f"[baseline] joint AUC {d_joint['auc_freq_same_words']:.3f}; "
                f"paired dAUC(attn - joint) {d_joint['delta_auc']:+.3f} "
                f"[{d_joint['ci_lo']:+.3f},{d_joint['ci_hi']:+.3f}] "
                f"sig={d_joint['significant']}")

    payload = {
        "model": cfg.model_key,
        "joint": d_joint,
        "freq_reproduction": d_freq,
        "gates": {"attention_auc_matches": bool(gate_attn),
                  "gate1_status": gate1_status,
                  "published_auc": published,
                  "recomputed_auc": float(auc_attn),
                  "d6_reproduced": bool(gate_d6),
                  "gate2_status": gate2_status,
                  "d6_source": d6_source},
        "constant_features": const_feats,
        "single_feature_aucs": F.single_feature_aucs(X, names, list(y),
                                                     rank_auc),
        "coefficients": M.full_fit_coefficients(X, y, names),
        "folds": folds,
        "params": {"features": names, "folds": args.folds,
                   "n_boot": args.n_boot, "seed": 42,
                   "protocol_frozen": "2026-07-16",
                   "no_pos": bool(args.no_pos),
                   "no_subwords": bool(subword_len is None),
                   "tokenizer_source": tokenizer_source},
    }
    out_dir = os.path.join(args.output_dir, "tables", cfg.model_key)
    jpath = R.write_reports(out_dir, cfg.model_key, payload)

    # per-word CSV for the supplement
    import csv
    cpath = os.path.join(out_dir, "lexical_features.csv")
    with open(cpath, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "src_word_id", "token", "label",
                    "attention_feat", *names, "joint_oof_score"])
        for i, r in enumerate(rows):
            w.writerow([r["pair_id"], r["src_word_id"], tokens[i], r["label"],
                        f"{attn_feat[i]:.6f}",
                        *[f"{v:.6f}" for v in X[i]],
                        f"{scores[i]:.6f}"])
    logger.info(f"[baseline] wrote {jpath} and {cpath}")


if __name__ == "__main__":
    main()
