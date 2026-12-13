"""pos_zh.py — coarse Chinese POS for pre-tokenized corpus tokens.

The corpus source tokens concatenate exactly to the sentence string, so
jieba's segments (which also concatenate exactly) can be mapped back to the
corpus tokens by character span. Each corpus token takes the coarse tag
(first letter of the jieba flag) of the jieba segment covering most of its
characters; ties go to the earlier segment. Deterministic; no RNG.

jieba is imported lazily so that the rest of the package works without it
(``--no-pos``); the error message says how to install.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

# Frozen coarse-tag inventory (FROZEN_PROTOCOL.md); anything else -> OTHER.
COARSE_TAGS: List[str] = ["n", "v", "a", "d", "p", "r", "m", "q", "c", "u", "t", "f"]


def _require_jieba():
    try:
        import jieba.posseg as pseg  # type: ignore
        import jieba  # noqa: F401
        return pseg
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "the POS feature needs jieba (`pip install jieba`); "
            "or run with --no-pos") from e


def tag_tokens(src_tokens: Sequence[str]) -> List[str]:
    """Coarse tag per corpus token via span mapping (see module docstring)."""
    pseg = _require_jieba()
    sent = "".join(src_tokens)
    # jieba segments with char spans
    segs: List[Tuple[int, int, str]] = []           # (start, end, coarse)
    pos = 0
    for w, flag in pseg.cut(sent):
        coarse = flag[:1] if flag else "x"
        segs.append((pos, pos + len(w), coarse))
        pos += len(w)
    # corpus-token spans
    tags: List[str] = []
    tpos = 0
    for tok in src_tokens:
        t0, t1 = tpos, tpos + len(tok)
        tpos = t1
        best_tag, best_ov = "OTHER", -1
        for (s0, s1, c) in segs:
            if s1 <= t0:
                continue
            if s0 >= t1:
                break
            ov = min(s1, t1) - max(s0, t0)
            if ov > best_ov:                         # ties -> earlier segment
                best_ov, best_tag = ov, (c if c in COARSE_TAGS else "OTHER")
        tags.append(best_tag)
    return tags


def tags_for_rows(rows: List[dict], pair_by_id: Dict[int, object],
                  progress=None) -> Dict[Tuple[int, int], str]:
    """Tag each pair's source sentence once; return (pair_id, wid) -> tag.

    ``progress(done, total)`` is called per pair when given."""
    out: Dict[Tuple[int, int], str] = {}
    needed = sorted({int(r["pair_id"]) for r in rows})
    cache: Dict[int, List[str]] = {}
    for k, pid in enumerate(needed, 1):
        cache[pid] = tag_tokens(pair_by_id[pid].src_tokens)
        if progress:
            progress(k, len(needed))
    for r in rows:
        pid, wid = int(r["pair_id"]), int(r["src_word_id"])
        tags = cache[pid]
        out[(pid, wid)] = tags[wid] if 0 <= wid < len(tags) else "OTHER"
    return out
