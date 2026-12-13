"""features.py — deterministic lexical features for the joint baseline.

Pure functions; no pipeline imports. The runner supplies the study object,
the per-word rows (from ``analysis.attach_src_word_ids``), the frequency
scores (from ``analysis.frequency_features``), an optional subword counter,
and optional POS tags. Output: a dense matrix + column names, row-aligned
with the input rows.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .pos_zh import COARSE_TAGS


def build_features(rows: List[dict],
                   pair_by_id: Dict[int, object],
                   freq_feats: Dict[Tuple[int, int], float],
                   stopwords: set,
                   subword_len: Optional[Callable[[str], int]] = None,
                   pos_by_key: Optional[Dict[Tuple[int, int], str]] = None,
                   ) -> Tuple[np.ndarray, List[str], List[str]]:
    """Return (X, feature_names, tokens) aligned with ``rows``.

    ``pair_by_id`` maps pair_id -> AlignedPair (for tokens and lengths);
    ``pos_by_key`` maps (pair_id, src_word_id) -> coarse tag (or None to
    drop POS columns); ``subword_len`` is the tokenizer counter (or None to
    drop that column).
    """
    names = ["neg_log_freq", "char_len", "rel_pos", "sent_len", "is_function"]
    if subword_len is not None:
        names.insert(2, "n_subwords")
    if pos_by_key is not None:
        names += [f"pos_{t}" for t in COARSE_TAGS] + ["pos_OTHER"]

    X = np.zeros((len(rows), len(names)), dtype=float)
    tokens: List[str] = []
    for i, r in enumerate(rows):
        pid, wid = int(r["pair_id"]), int(r["src_word_id"])
        p = pair_by_id[pid]
        tok = p.src_tokens[wid] if 0 <= wid < len(p.src_tokens) else ""
        tokens.append(tok)
        n_src = len(p.src_tokens)
        col = 0
        X[i, col] = freq_feats.get((pid, wid), 0.0); col += 1
        X[i, col] = len(tok); col += 1
        if subword_len is not None:
            X[i, col] = subword_len(tok); col += 1
        X[i, col] = wid / max(1, n_src - 1); col += 1
        X[i, col] = n_src; col += 1
        X[i, col] = 1.0 if tok in stopwords else 0.0; col += 1
        if pos_by_key is not None:
            tag = pos_by_key.get((pid, wid), "OTHER")
            j = COARSE_TAGS.index(tag) if tag in COARSE_TAGS else len(COARSE_TAGS)
            X[i, col + j] = 1.0
    return X, names, tokens


def resolve_stopwords(study, taxonomy_module=None):
    """(stopword_set, origin) — robust to checkouts where ``study.stopwords``
    is ``None`` (observed on a v4.2 deployment; there ``None`` means the
    pipeline's function-word test falls back to punctuation-only, since
    ``taxonomy._is_function_word`` skips the membership clause and the module
    defines no default list). Resolution: study.stopwords -> a taxonomy
    default list if one ever exists -> empty set, with a human-readable
    origin string for the log."""
    sw = getattr(study, "stopwords", None)
    if sw is not None:
        s = set(sw)
        return s, f"study.stopwords ({len(s)} entries)"
    if taxonomy_module is not None:
        for name in ("_DEFAULT_STOPWORDS", "DEFAULT_STOPWORDS", "STOPWORDS"):
            cand = getattr(taxonomy_module, name, None)
            if cand:
                s = set(cand)
                return s, f"taxonomy.{name} ({len(s)} entries)"
    return set(), ("empty — study.stopwords is None and taxonomy defines no "
                   "default list (function-word exclusion in this checkout "
                   "is punctuation-only); is_function will be constant 0")


def constant_columns(X: np.ndarray, names: Sequence[str]) -> List[str]:
    """Names of zero-variance columns (dead features on this population).

    Under the pipeline's ``drop_function_words=True`` the tracked classes
    contain no stopwords, so ``is_function`` is expected to land here; the
    runner keeps such columns for protocol fidelity but flags them loudly.
    """
    return [names[j] for j in range(X.shape[1])
            if float(np.ptp(X[:, j])) == 0.0]


def single_feature_aucs(X: np.ndarray, names: Sequence[str], labels: Sequence[int],
                        rank_auc: Callable) -> Dict[str, float]:
    """Descriptive per-column AUCs (direction as-is; report max(a, 1-a) too)."""
    out = {}
    y = list(labels)
    for j, name in enumerate(names):
        a = rank_auc(list(X[:, j]), y)
        out[name] = {"auc": float(a),
                     "auc_oriented": float(max(a, 1.0 - a)) if a == a else float("nan")}
    return out
