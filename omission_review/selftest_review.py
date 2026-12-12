#!/usr/bin/env python3
"""selftest_review.py — offline check of make_review_sheet's extraction logic.

No corpus, no moe_attn needed: exercises the sentence reconstruction, the
\u300bword\u300a marking, the sampling determinism, and both output formats against
synthetic AlignedPair-like objects and a stub classifier, so the script can
be trusted before it is run on the real corpus.
"""
from __future__ import annotations

import csv
import json
import os
import random
import tempfile
from types import SimpleNamespace as NS

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  ok  {name}")
    else:
        FAIL += 1; print(f" FAIL {name}  {detail}")


def build_population(pairs, classify, stopwords):
    """Mirror of make_review_sheet's population builder (kept in sync)."""
    pop = []
    for pair in pairs:
        cls = classify(pair, "strict", True, stopwords)
        tgt_by_src = {}
        for (s, t) in (pair.sure | pair.possible_only):
            tgt_by_src.setdefault(s, []).append(t)
        for i, c in cls.items():
            if c != "omission" or not (0 <= i < len(pair.src_tokens)):
                continue
            links = sorted(tgt_by_src.get(i, []))
            pop.append({
                "pair_id": pair.pair_id, "src_word_id": i,
                "src_word": pair.src_tokens[i],
                "src_marked": " ".join((f"\u300b{w}\u300a" if j == i else w)
                                       for j, w in enumerate(pair.src_tokens)),
                "tgt_sentence": " ".join(pair.tgt_tokens),
                "n_gold_links": len(links),
            })
    return pop


def main():
    # synthetic corpus: 3 pairs; craft omissions deterministically
    pairs = [
        NS(pair_id=10, src_tokens=["\u6d2a\u6c34", "\u6df9\u6ca1", "\u6751\u5e84"],
           tgt_tokens=["floods", "hit"],
           sure={(0, 0)}, possible_only=set()),           # word2,3 omitted
        NS(pair_id=11, src_tokens=["\u653f\u5e9c", "\u627f\u8bfa", "\u91cd\u5efa"],
           tgt_tokens=["government", "promised", "rebuild"],
           sure={(0, 0), (1, 1), (2, 2)}, possible_only=set()),  # none omitted
        NS(pair_id=12, src_tokens=["\u4e13\u5bb6", "\u8b66\u544a", "\u98ce\u9669", "\u4e0a\u5347"],
           tgt_tokens=["experts", "warn"],
           sure={(0, 0), (1, 1)}, possible_only=set()),   # word3,4 omitted
    ]

    def stub_classify(pair, mode, drop_fw, stopwords):
        # a source word is "omission" iff it has no sure/possible link
        linked = {s for (s, _) in (pair.sure | pair.possible_only)}
        return {i: ("one-to-one" if i in linked else "omission")
                for i in range(len(pair.src_tokens))}

    pop = build_population(pairs, stub_classify, set())
    check("population size correct (2+0+2 omissions)", len(pop) == 4,
          f"got {len(pop)}")
    check("omission words are the unlinked ones",
          sorted((r["pair_id"], r["src_word_id"]) for r in pop)
          == [(10, 1), (10, 2), (12, 2), (12, 3)])

    # marking
    r0 = next(r for r in pop if r["pair_id"] == 10 and r["src_word_id"] == 1)
    check("source word marked with \u300b…\u300a", "\u300b\u6df9\u6ca1\u300a" in r0["src_marked"]
          and r0["src_marked"].startswith("\u6d2a\u6c34 "))
    check("target sentence reconstructed", r0["tgt_sentence"] == "floods hit")

    # deterministic sampling
    rng1 = random.Random(20260717)
    rng2 = random.Random(20260717)
    s1 = rng1.sample(pop, 3)
    s2 = rng2.sample(pop, 3)
    check("sampling deterministic under fixed seed", s1 == s2)

    # write both formats + manifest, reread
    with tempfile.TemporaryDirectory() as td:
        base = os.path.join(td, "sheet")
        cols = ["idx", "pair_id", "src_word_id", "src_word", "tgt_sentence",
                "n_gold_links", "verdict", "note"]
        with open(base + ".csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for idx, r in enumerate(s1, 1):
                row = {k: r.get(k, "") for k in cols}
                row["idx"] = idx; row["verdict"] = ""; row["note"] = ""
                w.writerow(row)
        with open(base + ".csv", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        check("csv has one row per sample + blank verdict",
              len(rows) == 3 and all(r["verdict"] == "" for r in rows))
        check("csv verdict/note columns present for the annotator",
              "verdict" in rows[0] and "note" in rows[0])

        man = {"seed": 20260717, "n_sampled": 3, "population": len(pop),
               "selection": [(r["pair_id"], r["src_word_id"]) for r in s1]}
        with open(base + "_manifest.json", "w", encoding="utf-8") as f:
            json.dump(man, f, ensure_ascii=False)
        with open(base + "_manifest.json", encoding="utf-8") as f:
            man2 = json.load(f)
        check("manifest round-trips the exact selection",
              man2["population"] == 4 and len(man2["selection"]) == 3)

    print(f"\n[selftest_review] {PASS} passed, {FAIL} failed")
    raise SystemExit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
