#!/usr/bin/env python3
"""selftest.py — CPU-only validation of the sham package (no torch, no GPU).

    python selftest.py --moe-attn-dir /path/to/moe_attn

Checks, in order: (1) delete_target_word is field-by-field equivalent to the
pipeline's perturb.direct_to_omission on the case where they must coincide;
(2) link remapping after an arbitrary deletion; (3) matcher constraints,
preference order, and determinism; (4) build_sham_case end-to-end on a
synthetic pair; (5) frozen statistics on synthetic data with known answers,
including an exact sign-test value; (6) progress printer smoke test.
"""
from __future__ import annotations

import argparse
import io
import os
import sys

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok  {name}")
    else:
        FAIL += 1
        print(f" FAIL {name}  {detail}")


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

    from align_io import AlignedPair
    import perturb
    from sham_edit import matching, stats
    from sham_edit.progress import Progress

    # A pair with a mix of sure / possible links and posteriors.
    pair = AlignedPair(
        pair_id="t1",
        src_tokens=["s0", "s1", "s2"],
        tgt_tokens=["the", "counterpart", "filler", "tail"],
        sure={(0, 1), (2, 3)},
        possible_only={(1, 2)},
        posteriors={(0, 1): 0.9, (2, 3): 0.8, (1, 2): 0.3},
    )

    # (1) equivalence with the pipeline's real edit -------------------------
    a = perturb.direct_to_omission(pair, 0)          # removes j=1
    b = matching.delete_target_word(pair, 1)
    same = (a.tgt_tokens == b.tgt_tokens and a.sure == b.sure
            and a.possible_only == b.possible_only
            and a.posteriors == b.posteriors
            and a.src_tokens == b.src_tokens and a.pair_id == b.pair_id)
    check("delete_target_word == perturb.direct_to_omission (same j)", same)

    # (2) remap correctness on an arbitrary deletion ------------------------
    c = matching.delete_target_word(pair, 2)         # remove "filler"
    check("remap drops links to the deleted word",
          (1, 2) not in c.possible_only and len(c.possible_only) == 0)
    check("remap shifts higher indices down", (2, 2) in c.sure
          and (0, 1) in c.sure and c.tgt_tokens == ["the", "counterpart", "tail"])
    check("posteriors follow the remap", c.posteriors.get((2, 2)) == 0.8
          and (1, 2) not in c.posteriors)

    # (3) matcher constraints / preference / determinism --------------------
    # candidates for src word 0 (aligned target j_real=1): must exclude j=1
    # (real), j=2 is allowed (possible link is to s1, not s0). tok_len=len.
    j, diag = matching.choose_sham_target(pair, 0, 1, len)
    check("matcher never picks the real target", j != 1)
    check("matcher never picks a word linked to the source word",
          not ((0, j) in pair.sure or (0, j) in pair.possible_only))
    # length preference: "filler"(6) is closer to "counterpart"(11) than
    # "the"(3) or "tail"(4)? |6-11|=5, |4-11|=7, |3-11|=8 -> picks j=2.
    check("matcher prefers the closest subword length", j == 2, f"got {j}")
    j2, _ = matching.choose_sham_target(pair, 0, 1, len)
    check("matcher is deterministic", j2 == j)
    # punctuation exclusion
    p2 = AlignedPair(pair_id="t2", src_tokens=["s0"],
                     tgt_tokens=["x", "，", "yy"], sure={(0, 0)},
                     possible_only=set(), posteriors={})
    j3, _ = matching.choose_sham_target(p2, 0, 0, len)
    check("matcher skips punctuation", j3 == 2, f"got {j3}")
    # empty candidate pool -> None
    p3 = AlignedPair(pair_id="t3", src_tokens=["s0"],
                     tgt_tokens=["only", "。"], sure={(0, 0)},
                     possible_only=set(), posteriors={})
    j4, d4 = matching.choose_sham_target(p3, 0, 0, len)
    check("empty pool returns None with diagnostics", j4 is None
          and d4["n_candidates"] == 0)
    # multi-character punctuation is also excluded (hardening 2026-07-15)
    p4 = AlignedPair(pair_id="t4", src_tokens=["s0"],
                     tgt_tokens=["real", "...", "--", "word"], sure={(0, 0)},
                     possible_only=set(), posteriors={})
    j5, _ = matching.choose_sham_target(p4, 0, 0, len)
    check("matcher skips multi-char punctuation", j5 == 3, f"got {j5}")

    # (4) end-to-end sham construction --------------------------------------
    sp, d = matching.build_sham_case(pair, 0, 1, len)
    check("sham pair drops exactly one target word",
          sp is not None and len(sp.tgt_tokens) == len(pair.tgt_tokens) - 1)
    check("diagnostics carry both words and gaps",
          {"tgt_word_real", "tgt_word_sham", "tok_len_gap",
           "pos_gap"} <= set(d))
    check("measured word's own alignment survives the sham edit",
          (0, 1) in sp.sure)   # j_sham=2 removed; (0,1) unshifted

    # (5) statistics on synthetic data with known answers -------------------
    import numpy as np
    rng = np.random.default_rng(0)
    d_real = list(0.010 + rng.normal(0, 0.002, 200))
    d_sham = list(rng.normal(0, 0.002, 200))
    v = stats.paired_verdict(d_real, d_sham, n_boot=200, seed=42)
    check("known positive case -> mechanical excluded",
          v["mechanical_excluded"] is True)
    check("sham-alone CI straddles zero on null sham",
          v["sham_ci_contains_zero"] is True)
    d_null = list(rng.normal(0, 0.002, 200))
    v0 = stats.paired_verdict(d_null, list(rng.normal(0, 0.002, 200)),
                              n_boot=200, seed=42)
    check("null case -> not excluded", v0["mechanical_excluded"] is False)
    # exact sign test: 8 positives / 2 negatives of 10 -> 112/1024
    p = stats.sign_test_p([1] * 8 + [-1] * 2)
    check("sign test exact value", abs(p - 112 / 1024) < 1e-12, f"p={p}")
    check("sign test ties dropped", stats.sign_test_p([0.0, 0.0]) == 1.0)
    v_t = stats.paired_verdict([0.0, 0.01, 0.02], [0.0, 0.0, 0.0],
                               n_boot=50, seed=1)
    check("paired ties counted", v_t.get("paired_n_ties") == 1,
          f"got {v_t.get('paired_n_ties')}")

    # (6) progress smoke (non-TTY branch) ------------------------------------
    buf = io.StringIO()
    pr = Progress(total=25, label="[t]", line_every=10, stream=buf)
    for i in range(1, 26):
        pr.update(i)
    pr.finish()
    out = buf.getvalue()
    check("progress prints periodic lines with ETA fields",
          "25/25" in out and "elapsed" in out)

    print(f"\n[selftest] {PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
