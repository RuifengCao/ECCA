#!/usr/bin/env python3
"""make_review_sheet.py — build a null-aligned (omission) audit sheet for the annotator.

WHY. The study's dependent variable splits each source word into one-to-one
(has a gold-aligned target word) vs omission (no gold alignment). "Unaligned"
is treated as "omitted" — but an empty alignment can also mean the aligner
missed a real link, or the concept was rendered non-compositionally. This
script samples the omission-labeled words and lays each one next to its full
source and target sentence so a bilingual expert can judge, per item, whether
it is a TRUE omission or a labeling artifact. The resulting rate quantifies
the purity of the omission label — the assumption the whole E5/E8/E9 line
rests on.

Runs on CPU from the corpus alone; reuses the pipeline's own E0 preparation
and taxonomy so the sampled population is EXACTLY the one the paper analyzes.

Usage (on a box that has the corpus):
    python make_review_sheet.py \
        --moe-attn-dir /path/to/moe_attn \
        --align-dir ./TsinghuaAlignmentEvalSet \
        --n 250 --seed 20260717 \
        --out omission_review_sheet

Outputs (under --out):
  omission_review_sheet.csv   one row per sampled word, with a blank
                              "verdict" column for the annotator (true_omission /
                              aligner_miss / non_compositional / function_word
                              / other) and a "note" column.
  omission_review_sheet.md    the same, human-readable, with the source word
                              marked \u300bword\u300a inside the source sentence.
  sampling_manifest.json      seed, N, population size, per-model counts, and
                              the exact selection so the audit is reproducible.

Give the annotator the .md (easy to read) or the .csv (easy to fill); the manifest
lets anyone reproduce the identical sample.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys


def _add_moe_attn(explicit):
    cands = [explicit] if explicit else []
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
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--moe-attn-dir", default=None)
    ap.add_argument("--align-dir", default=None)
    ap.add_argument("--dataset-version", choices=["auto", "v1", "v2"],
                    default="auto")
    ap.add_argument("--omission-mode", choices=["strict", "relaxed"],
                    default="strict")
    ap.add_argument("--target-n", type=int, default=1500)
    ap.add_argument("--n", type=int, default=250,
                    help="how many omission words to sample for review")
    ap.add_argument("--seed", type=int, default=20260717)
    ap.add_argument("--out", default="omission_review_sheet")
    args = ap.parse_args()

    moe = _add_moe_attn(args.moe_attn_dir)
    from dataclasses import replace
    from config import Config
    from common import get_logger
    import run as pipeline
    import taxonomy
    import random

    logger = get_logger("review", os.devnull)
    cfg = Config(output_dir=".", dataset_version=args.dataset_version,
                 omission_mode=args.omission_mode, target_n=args.target_n)
    if args.align_dir is not None:
        cfg = replace(cfg, align_dir=args.align_dir)

    # EXACT paper population: same E0 preparation, same selected pairs.
    study = pipeline.stage_e0_prepare(cfg, logger)
    # study.selected holds indices into study.pairs (the 1492 analyzed pairs);
    # the omission population must be drawn from THESE, not the full corpus.
    sel_pairs = [study.pairs[k] for k in study.selected]
    print(f"[review] corpus prepared: {len(study.pairs)} usable pairs; "
          f"{len(sel_pairs)} selected (analyzed) pairs")

    # Collect every omission-labeled source word with its sentence context.
    pop = []
    for pair in sel_pairs:
        cls = taxonomy.classify_pair(pair, study.omission_mode, True,
                                     study.stopwords)
        # target indices each source word links to (sure ∪ possible), for
        # display only — the label itself comes from classify_pair.
        tgt_by_src = {}
        for (s, t) in (pair.sure | pair.possible_only):
            tgt_by_src.setdefault(s, []).append(t)
        for i, c in cls.items():
            if c != "omission":
                continue
            if not (0 <= i < len(pair.src_tokens)):
                continue
            links = sorted(tgt_by_src.get(i, []))
            pop.append({
                "pair_id": pair.pair_id,
                "src_word_id": i,
                "src_word": pair.src_tokens[i],
                "src_sentence": " ".join(pair.src_tokens),
                "src_marked": " ".join(
                    (f"\u300b{w}\u300a" if j == i else w)
                    for j, w in enumerate(pair.src_tokens)),
                "tgt_sentence": " ".join(pair.tgt_tokens),
                "n_gold_links": len(links),
                "linked_tgt_words": " ".join(pair.tgt_tokens[t] for t in links
                                             if 0 <= t < len(pair.tgt_tokens)),
            })
    print(f"[review] omission-labeled words in selected pairs: {len(pop)}")

    n = min(args.n, len(pop))
    rng = random.Random(args.seed)
    sample = rng.sample(pop, n)
    sample.sort(key=lambda r: (r["pair_id"], r["src_word_id"]))

    os.makedirs(args.out, exist_ok=True)
    base = os.path.join(args.out, "omission_review_sheet")

    cols = ["idx", "pair_id", "src_word_id", "src_word", "src_sentence",
            "tgt_sentence", "n_gold_links", "linked_tgt_words",
            "verdict", "note"]
    with open(base + ".csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for idx, r in enumerate(sample, 1):
            row = {k: r.get(k, "") for k in cols}
            row["idx"] = idx
            row["verdict"] = ""   # the annotator fills: true_omission / aligner_miss
            row["note"] = ""      #   / non_compositional / function_word / other
            w.writerow(row)

    with open(base + ".md", "w", encoding="utf-8") as f:
        f.write("# Omission-label audit sheet (null-aligned review)\n\n")
        f.write(f"Sample of **{n}** words labeled *omission* "
                f"(no gold alignment), drawn from **{len(pop)}** such words "
                f"across {len(sel_pairs)} selected pairs. Seed {args.seed}.\n\n")
        f.write("For each item, decide whether the marked source word "
                "\u300b…\u300a is a **true omission** (the concept is absent from the "
                "target) or a labeling artifact:\n\n"
                "- `true_omission` — genuinely not translated\n"
                "- `aligner_miss` — it *is* translated; the aligner missed "
                "the link\n"
                "- `non_compositional` — rendered inside a phrase, no "
                "word-level counterpart\n"
                "- `function_word` — should not carry content alignment\n"
                "- `other` — explain in the note\n\n---\n\n")
        for idx, r in enumerate(sample, 1):
            f.write(f"**{idx}.** (pair {r['pair_id']}, word "
                    f"{r['src_word_id']}) — source word: **{r['src_word']}**\n\n")
            f.write(f"- SRC: {r['src_marked']}\n")
            f.write(f"- TGT: {r['tgt_sentence']}\n")
            f.write(f"- gold links for this word: {r['n_gold_links']}\n")
            f.write(f"- verdict: ______________   note: \n\n")

    manifest = {
        "seed": args.seed, "n_sampled": n, "population": len(pop),
        "n_selected_pairs": len(sel_pairs), "n_usable_pairs": len(study.pairs), "omission_mode": args.omission_mode,
        "dataset_version": args.dataset_version, "target_n": args.target_n,
        "selection": [(r["pair_id"], r["src_word_id"]) for r in sample],
        "note": "classify_pair(drop_function_words=True); population is the "
                "exact omission set the paper analyzes.",
    }
    with open(os.path.join(args.out, "sampling_manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"[review] wrote {base}.csv, {base}.md, and sampling_manifest.json")
    print(f"[review] hand the annotator the .md (readable) or .csv (fillable); "
          f"the manifest reproduces this exact sample.")


if __name__ == "__main__":
    main()
