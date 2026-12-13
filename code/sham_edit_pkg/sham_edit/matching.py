"""matching.py — sham-target selection and target-word deletion.

Requires the ``moe_attn`` package directory on ``sys.path`` (the entry points
do this for you). Only two things live here:

* :func:`delete_target_word` — remove one target word by index and remap all
  alignment structure. Deliberately a field-by-field mirror of the remap in
  ``perturb.direct_to_omission`` (the pipeline's real edit); the selftest
  asserts the two produce identical pairs on the case where they must
  coincide.
* :func:`choose_sham_target` / :func:`build_sham_case` — pick, for a given
  source word and its real deleted target, an *unrelated* target word matched
  on subword length and position, deterministically (no RNG anywhere).
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

try:
    from align_io import AlignedPair
except ImportError as e:  # pragma: no cover - guidance only
    raise ImportError(
        "matching.py needs the moe_attn package on sys.path "
        "(pass --moe-attn-dir to run_sham.py / selftest.py)") from e

try:  # keep the punctuation convention identical to the pipeline's taxonomy
    from taxonomy import _DEFAULT_PUNCT as PUNCT
except Exception:  # pragma: no cover - fallback copy of the same set
    PUNCT = set("，。、；：？！“”‘’（）《》【】—…·.,;:?!\"'()[]{}<>-—/\\")


def delete_target_word(pair: AlignedPair, j: int) -> Optional[AlignedPair]:
    """Return a new pair with target word ``j`` removed and links remapped.

    Mirror of the remap inside ``perturb.direct_to_omission``: links to ``j``
    disappear, links beyond ``j`` shift down by one, posteriors follow.
    Returns None when ``j`` is out of range.
    """
    if not (0 <= j < len(pair.tgt_tokens)):
        return None

    new_tgt = pair.tgt_tokens[:j] + pair.tgt_tokens[j + 1:]

    def remap(j2: int) -> Optional[int]:
        if j2 == j:
            return None
        return j2 - 1 if j2 > j else j2

    def remap_links(links):
        out = set()
        for (s, t) in links:
            nt = remap(t)
            if nt is not None:
                out.add((s, nt))
        return out

    new_post = {}
    for (s, t), p in pair.posteriors.items():
        nt = remap(t)
        if nt is not None:
            new_post[(s, nt)] = p

    return AlignedPair(
        pair_id=pair.pair_id,
        src_tokens=list(pair.src_tokens),
        tgt_tokens=new_tgt,
        sure=remap_links(pair.sure),
        possible_only=remap_links(pair.possible_only),
        posteriors=new_post,
    )


def _linked_to(pair: AlignedPair, src_word_id: int, j: int) -> bool:
    """True when target ``j`` carries a sure OR possible link to the word."""
    return (src_word_id, j) in pair.sure or (src_word_id, j) in pair.possible_only


def choose_sham_target(pair: AlignedPair, src_word_id: int, j_real: int,
                       tok_len: Callable[[str], int]
                       ) -> Tuple[Optional[int], Dict]:
    """Deterministically pick the sham target index for one case.

    Constraints (all must hold): ``j != j_real``; no sure/possible link
    between the measured source word and ``j``; the token is neither
    punctuation nor empty. Preference (lexicographic minimum):
    ``(|subword-length gap|, |position gap|, |char-length gap|, j)``.
    Returns ``(j_sham, diagnostics)``; ``(None, diagnostics)`` when the
    candidate pool is empty.
    """
    real_tok = pair.tgt_tokens[j_real]
    real_tl, real_cl = tok_len(real_tok), len(real_tok)

    candidates = [
        j for j, tok in enumerate(pair.tgt_tokens)
        if j != j_real
        and not _linked_to(pair, src_word_id, j)
        and tok.strip()
        and not all(ch in PUNCT for ch in tok.strip())
    ]
    diag: Dict = {"n_candidates": len(candidates),
                  "j_real": j_real, "tgt_word_real": real_tok,
                  "tok_len_real": real_tl}
    if not candidates:
        return None, diag

    def key(j: int):
        tok = pair.tgt_tokens[j]
        return (abs(tok_len(tok) - real_tl), abs(j - j_real),
                abs(len(tok) - real_cl), j)

    j_sham = min(candidates, key=key)
    sham_tok = pair.tgt_tokens[j_sham]
    diag.update({"j_sham": j_sham, "tgt_word_sham": sham_tok,
                 "tok_len_sham": tok_len(sham_tok),
                 "tok_len_gap": abs(tok_len(sham_tok) - real_tl),
                 "pos_gap": abs(j_sham - j_real)})
    return j_sham, diag


def build_sham_case(pair: AlignedPair, src_word_id: int, j_real: int,
                    tok_len: Callable[[str], int]
                    ) -> Tuple[Optional[AlignedPair], Dict]:
    """Choose the sham target and return the sham-edited pair + diagnostics."""
    j_sham, diag = choose_sham_target(pair, src_word_id, j_real, tok_len)
    if j_sham is None:
        return None, diag
    return delete_target_word(pair, j_sham), diag
