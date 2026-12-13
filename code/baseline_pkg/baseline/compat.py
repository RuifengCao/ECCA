"""compat.py — pipeline-first resolution with verbatim vendored fallbacks.

Why this exists: the published D6 artifacts (``tables/<m>/delta_auc.json``,
including their ``reconstruction`` block) carry the exact output signature of
the analysis-module version bundled with the paper's code appendix, but some
deployed checkouts (observed: ``moe_attn_v10``) predate those helpers —
``analysis.attach_src_word_ids`` and friends are simply absent there.

Resolution rule: for each of the four helpers the runner asks
:func:`resolve`, which returns the **pipeline's own function when it
exists** and otherwise the vendored copy below — a verbatim, unmodified
transcription from the version whose outputs match the published
``delta_auc.json`` (the only mechanical adaptations, marked ``[compat]``,
are dependency lookups: the peak function and ``rank_auc`` are themselves
resolved pipeline-first, and ``study.source_word_class`` falls back to
``taxonomy.classify_pair`` — the call path the sham package already
exercised successfully on the v10 deployment). Every substitution is
logged. The two consistency gates remain the arbiter: if a vendored copy
disagreed with whatever produced the published numbers, gate 1/2 would fail
bit-for-bit and the run refuses to be comparable.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Iterable, List, Tuple

import numpy as np

_PIPELINE = None


def use_pipeline(analysis_module) -> None:
    """Register the deployed ``analysis`` module (called once by the runner)."""
    global _PIPELINE
    _PIPELINE = analysis_module


def resolve(name: str, logger=None):
    """Pipeline's ``analysis.<name>`` when present, else the vendored copy."""
    fn = getattr(_PIPELINE, name, None) if _PIPELINE is not None else None
    if fn is not None:
        if logger:
            logger.info(f"[baseline] using pipeline analysis.{name}")
        return fn
    fn = globals()[name]
    if logger:
        logger.info(f"[baseline] pipeline lacks analysis.{name} — "
                    f"using the vendored copy (see baseline/compat.py)")
    return fn


def _peak_fn():
    return getattr(_PIPELINE, "_peak_incoming", None) or _peak_incoming


def _rank_fn():
    return getattr(_PIPELINE, "rank_auc", None) or rank_auc


# ---------------------------------------------------------------------------
# Vendored verbatim below (adaptations marked [compat]).
# ---------------------------------------------------------------------------

def _peak_incoming(cap, cols: List[int]) -> float:
    """Max over (layer, target token) of normalised attention landing on ``cols``."""
    best = 0.0
    La, T, S = cap.attn.shape
    for i in range(La):
        for t in range(T):
            s = float(cap.total_mass[i, t])
            if s <= 0:
                continue
            val = float(cap.attn[i, t][cols].sum()) / s
            if val > best:
                best = val
    return best


def rank_auc(scores: List[float], labels: List[int]) -> float:
    """AUC via the Mann-Whitney U statistic (no sklearn). Label 1 is the positive."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return float("nan")
    allv = sorted(scores)
    ranks = {}
    i = 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j] == allv[i]:
            j += 1
        avg = (i + j - 1) / 2.0 + 1.0           # 1-based average rank for ties
        for k in range(i, j):
            ranks[allv[k]] = avg
        i = j
    sum_pos = sum(ranks[s] for s in pos)
    u = sum_pos - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def frequency_features(study, keys: Iterable[Tuple[int, int]]
                       ) -> Dict[Tuple[int, int], float]:
    """E6/D6 — ``-log(corpus_freq+1)`` for exactly the requested keys."""
    freq: Counter = Counter()
    for p in study.pairs:
        freq.update(p.src_tokens)
    by_id = {p.pair_id: p for p in study.pairs}
    out: Dict[Tuple[int, int], float] = {}
    for (pid, wid) in keys:
        p = by_id.get(pid)
        if p is None:
            continue
        tok = p.src_tokens[wid] if 0 <= wid < len(p.src_tokens) else ""
        out[(pid, wid)] = -math.log(freq.get(tok, 0) + 1.0)
    return out


def _source_word_class(study, k: int) -> Dict[int, str]:
    """[compat] study.source_word_class when present; else taxonomy.classify_pair
    with the pipeline defaults (drop_function_words=True) — the same call the
    sham package exercised on the v10 deployment."""
    f = getattr(study, "source_word_class", None)
    if f is not None:
        return f(k)
    import taxonomy
    return taxonomy.classify_pair(study.pairs[k], study.omission_mode,
                                  True, study.stopwords)


def attach_src_word_ids(captures, study) -> Tuple[List[dict], dict]:
    """D6 — attention rows with a VERIFIED (pair_id, src_word_id) key, covering
    legacy captures (reconstruction by per-pair, per-class ascending order;
    pairs failing the count check are excluded and counted, never guessed)."""
    peak = _peak_fn()                                    # [compat]
    by_pair_id = {p.pair_id: k for k, p in enumerate(study.pairs)}
    rows: List[dict] = []
    n_stored = n_rec = n_drop = 0
    for cap in captures:
        ents = [w for w in cap.tracked_words if w["class"] in ("direct", "omission")]
        if all(int(w.get("src_word_id", -1)) >= 0 for w in ents):
            for w in ents:
                rows.append({"pair_id": int(cap.pair_id),
                             "src_word_id": int(w["src_word_id"]),
                             "label": 1 if w["class"] == "direct" else 0,
                             "feat": float(peak(cap, w["cols"]))})
                n_stored += 1
            continue
        k = by_pair_id.get(int(cap.pair_id))
        if k is None:
            n_drop += 1
            continue
        swc = {i: c for i, c in _source_word_class(study, k).items()  # [compat]
               if c in ("direct", "omission")}
        ids = {cls: sorted(i for i, c in swc.items() if c == cls)
               for cls in ("direct", "omission")}
        file_by_cls = {cls: [w for w in ents if w["class"] == cls]
                       for cls in ("direct", "omission")}
        if any(len(file_by_cls[c]) != len(ids[c]) for c in ("direct", "omission")):
            n_drop += 1                            # a projection skip broke the order
            continue
        for cls in ("direct", "omission"):
            for w, wid in zip(file_by_cls[cls], ids[cls]):
                rows.append({"pair_id": int(cap.pair_id), "src_word_id": int(wid),
                             "label": 1 if cls == "direct" else 0,
                             "feat": float(peak(cap, w["cols"]))})
                n_rec += 1
    return rows, {"n_rows": len(rows), "n_stored": n_stored,
                  "n_reconstructed": n_rec, "n_pairs_dropped": n_drop}


def delta_auc_cluster_bootstrap(attn_rows: List[dict],
                                freq_feats: Dict[Tuple[int, int], float],
                                n_boot: int = 400, seed: int = 0) -> dict:
    """D6 — paired ΔAUC with the pair-cluster bootstrap (verbatim)."""
    ra = _rank_fn()                                      # [compat]
    joined = [(r["pair_id"], r["feat"],
               freq_feats[(r["pair_id"], r["src_word_id"])], r["label"])
              for r in attn_rows
              if (r["pair_id"], r["src_word_id"]) in freq_feats]
    if not joined:
        return {"note": "no joined words", "n_joined": 0}
    pids = np.array([j[0] for j in joined])
    fa = np.array([j[1] for j in joined], float)      # attention feature
    ff = np.array([j[2] for j in joined], float)      # other feature
    y = np.array([j[3] for j in joined], int)

    def _auc(scores, labels):
        return ra(list(scores), list(labels))

    auc_a = _auc(fa, y)
    auc_f = _auc(ff, y)

    uniq = np.unique(pids)
    idx_of = {p: np.where(pids == p)[0] for p in uniq}
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        sample = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_of[p] for p in sample])
        yb = y[idx]
        if yb.min() == yb.max():                     # degenerate resample
            deltas[b] = np.nan
            continue
        deltas[b] = _auc(fa[idx], yb) - _auc(ff[idx], yb)
    deltas = deltas[~np.isnan(deltas)]
    lo, hi = (float(np.percentile(deltas, 2.5)),
              float(np.percentile(deltas, 97.5))) \
        if deltas.size else (float("nan"), float("nan"))
    return {
        "auc_attention": float(auc_a),
        "auc_freq_same_words": float(auc_f),          # per-model, same word set
        "delta_auc": float(auc_a - auc_f),
        "ci_lo": lo, "ci_hi": hi,
        "n_boot": int(deltas.size),
        "n_pairs": int(uniq.size),
        "n_joined": int(len(joined)),
        "significant": bool(lo == lo and lo > 0.0),
    }
