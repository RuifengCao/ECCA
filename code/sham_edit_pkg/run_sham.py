#!/usr/bin/env python3
"""run_sham.py — length/position-matched sham-deletion control for E9.

Loads the model through the moe_attn pipeline, rebuilds the exact E9 case set
(same seed), and for each case runs three forward passes — original, real
edit, sham edit — measuring the same peak-incoming binding feature. Applies
the rule in FROZEN_DECISION_RULE.md and writes per-case + verdict outputs
under ``<output-dir>/tables/<model>/``.

Example:
    python run_sham.py --model gptoss --align-dir /data/TsinghuaAlignmentEvalSet \
        --output-dir outputs --moe-attn-dir /work/moe_attn
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace


def _add_moe_attn_to_path(explicit: str | None) -> str:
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
    ap.add_argument("--model", required=True, help="model key (e.g. gptoss)")
    ap.add_argument("--moe-attn-dir", default=None,
                    help="path to the moe_attn package directory")
    ap.add_argument("--output-dir", default="outputs",
                    help="the SAME outputs dir used for E9 (config parity)")
    ap.add_argument("--align-dir", default=None)
    ap.add_argument("--dataset-version", choices=["auto", "v1", "v2"], default="auto")
    ap.add_argument("--omission-mode", choices=["strict", "relaxed"], default="strict")
    ap.add_argument("--target-n", type=int, default=1500)
    ap.add_argument("--source", choices=["huggingface", "modelscope"],
                    default="modelscope")
    ap.add_argument("--model-cache-dir", default=None)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--precision", choices=["auto", "bf16", "4bit"], default="auto")
    ap.add_argument("--head-reduction", choices=["sum", "mean"], default="sum")
    ap.add_argument("--seq-len-cap", type=int, default=128)
    ap.add_argument("--subset", type=int, default=None,
                    help="cases per model (default: pipeline perturbation_subset)")
    ap.add_argument("--n-boot", type=int, default=400)
    ap.add_argument("--fresh", action="store_true",
                    help="ignore an existing sham_cases.jsonl (renames it)")
    args = ap.parse_args()

    moe_dir = _add_moe_attn_to_path(args.moe_attn_dir)

    # --- pipeline imports (after path setup) ---------------------------------
    from config import Config
    from common import get_logger
    import run as pipeline
    import perturb
    import model_io
    from taxonomy import classify_pair
    from sham_edit import matching, stats, report
    from sham_edit.progress import Progress

    os.makedirs(args.output_dir, exist_ok=True)
    logger = get_logger("sham_edit",
                        os.path.join(args.output_dir, "sham_run.log"))
    logger.info(f"[sham] moe_attn at {moe_dir}")

    base = Config(output_dir=args.output_dir,
                  head_reduction=args.head_reduction,
                  device=args.device, precision=args.precision,
                  source=args.source, model_cache_dir=args.model_cache_dir,
                  dataset_version=args.dataset_version,
                  omission_mode=args.omission_mode, target_n=args.target_n,
                  seq_len_cap=args.seq_len_cap)
    if args.align_dir is not None:
        base = replace(base, align_dir=args.align_dir)
    cfg = replace(base, model_key=args.model)

    # --- study + model exactly as run.py's --perturbation-only path ----------
    study = pipeline.stage_e0_prepare(cfg, logger)
    probe = pipeline.stage_e1_probe(cfg, logger)
    if probe is None:
        raise SystemExit("model probe failed; see log")
    loaded = probe["loaded"]

    subset = args.subset or cfg.perturbation_subset
    triples = perturb.make_perturbations(
        [study.pairs[k] for k in study.selected], subset=subset,
        omission_mode=study.omission_mode,
        drop_function_words=cfg.drop_function_words,
        stopwords=study.stopwords, seed=cfg.seed)
    logger.info(f"[sham] {len(triples)} E9 cases rebuilt (seed {cfg.seed}).")

    # Consistency guard: if this model's E9 verdict file exists, its planned
    # case count must match ours — a mismatch means different corpus/flags,
    # i.e. these would NOT be the E9 cases. Warn loudly, do not proceed
    # silently into an incomparable run.
    e9_path = os.path.join(args.output_dir, "tables", cfg.model_key,
                           "perturbation.json")
    if os.path.exists(e9_path):
        e9 = json.load(open(e9_path, encoding="utf-8"))
        if int(e9.get("n_planned", -1)) != len(triples):
            logger.warning(
                f"[sham] E9 planned {e9.get('n_planned')} cases but this run "
                f"rebuilt {len(triples)} — corpus/flags differ from the E9 "
                f"run; the paired comparison would not be over the E9 cases. "
                f"Check --align-dir/--target-n/--omission-mode before "
                f"trusting the output.")
        else:
            logger.info(f"[sham] case-set matches E9 (n_planned="
                        f"{e9['n_planned']}).")

    tokenizer = getattr(loaded, "tokenizer", None)

    def tok_len(w: str) -> int:
        if tokenizer is not None:
            try:
                return len(tokenizer.encode(w, add_special_tokens=False))
            except Exception:
                pass
        return len(w)

    out_dir = os.path.join(args.output_dir, "tables", cfg.model_key)
    os.makedirs(out_dir, exist_ok=True)
    jsonl = os.path.join(out_dir, "sham_cases.jsonl")
    if args.fresh and os.path.exists(jsonl):
        os.replace(jsonl, jsonl + ".bak")
    done = set()
    if os.path.exists(jsonl):
        with open(jsonl, encoding="utf-8") as f:
            done = {json.loads(line)["pair_id"] for line in f if line.strip()}
        logger.info(f"[sham] resuming: {len(done)} cases already on disk.")

    prog = Progress(total=len(triples), label=f"[sham:{cfg.model_key}]")
    with open(jsonl, "a", encoding="utf-8") as sink:
        for i, (orig, real_pair, wid) in enumerate(triples, 1):
            if orig.pair_id in done:
                prog.update(i, "cached")
                continue
            rec = {"pair_id": orig.pair_id, "src_word_id": int(wid),
                   "src_word": orig.src_tokens[wid]}
            tgts = orig.sure_targets(wid)
            assert len(tgts) == 1, (
                f"case {orig.pair_id}: expected a unique sure target for "
                f"word {wid}, got {sorted(tgts)} — case construction drifted")
            j_real = next(iter(tgts))
            sham_pair, diag = matching.build_sham_case(orig, wid, j_real, tok_len)
            rec.update(diag)
            if sham_pair is None:
                rec["excluded"] = "no_sham_candidate"
            else:
                swc0 = classify_pair(orig, study.omission_mode,
                                     cfg.drop_function_words, study.stopwords)
                swcR = classify_pair(real_pair, study.omission_mode,
                                     cfg.drop_function_words, study.stopwords)
                swcS = classify_pair(sham_pair, study.omission_mode,
                                     cfg.drop_function_words, study.stopwords)
                cap0 = model_io.capture_pair(loaded, cfg, orig, swc0, logger)
                capR = model_io.capture_pair(loaded, cfg, real_pair, swcR, logger)
                capS = model_io.capture_pair(loaded, cfg, sham_pair, swcS, logger)
                if cap0 is None or capR is None or capS is None:
                    rec["excluded"] = "capture_failed"
                else:
                    f0 = pipeline._peak_binding_for_word(cap0, wid)
                    fR = pipeline._peak_binding_for_word(capR, wid)
                    fS = pipeline._peak_binding_for_word(capS, wid)
                    if f0 is None or fR is None or fS is None:
                        rec["excluded"] = "word_untracked"
                    else:
                        rec.update({"f_orig": f0, "f_real": fR, "f_sham": fS,
                                    "d_real": f0 - fR, "d_sham": f0 - fS,
                                    "d_paired": (f0 - fR) - (f0 - fS)})
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
            sink.flush()
            prog.update(i, f"pair {orig.pair_id}")
    prog.finish()

    # --- verdict from the full on-disk record (idempotent) -------------------
    recs = [json.loads(l) for l in open(jsonl, encoding="utf-8") if l.strip()]
    ok = [r for r in recs if "excluded" not in r]
    exclusions = {}
    for r in recs:
        if "excluded" in r:
            exclusions[r["excluded"]] = exclusions.get(r["excluded"], 0) + 1
    import numpy as np
    def med(key):
        vals = [r[key] for r in ok if key in r]
        return float(np.median(vals)) if vals else float("nan")
    match_summary = {"median_tok_len_gap": med("tok_len_gap"),
                     "median_pos_gap": med("pos_gap"),
                     "median_n_candidates": med("n_candidates")}
    verdict = stats.paired_verdict([r["d_real"] for r in ok],
                                   [r["d_sham"] for r in ok],
                                   n_boot=args.n_boot, seed=cfg.seed)
    params = {"subset": subset, "seed": cfg.seed, "n_boot": args.n_boot,
              "omission_mode": study.omission_mode,
              "head_reduction": cfg.head_reduction,
              "seq_len_cap": cfg.seq_len_cap, "precision": args.precision,
              "rule_frozen": "2026-07-15"}
    jpath = report.write_reports(out_dir, cfg.model_key, verdict,
                                 exclusions, match_summary, params)
    logger.info(
        f"[sham] n={verdict['n_cases']} | paired median x1e3="
        f"{verdict['paired_median']*1e3:.1f} "
        f"CI[{verdict['paired_ci_lo']*1e3:.1f},{verdict['paired_ci_hi']*1e3:.1f}]"
        f" | sham median x1e3={verdict['sham_median']*1e3:.1f} "
        f"CI[{verdict['sham_ci_lo']*1e3:.1f},{verdict['sham_ci_hi']*1e3:.1f}]"
        f" | sign p={verdict['paired_sign_test_p']:.2e}"
        f" | mechanical_excluded={verdict['mechanical_excluded']}")
    logger.info(f"[sham] wrote {jpath}")


if __name__ == "__main__":
    main()
