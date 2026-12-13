"""model.py — the frozen no-tuning classifier and grouped OOF scoring.

LogisticRegression(C=1.0, lbfgs, max_iter=1000) in a Pipeline with
StandardScaler; 5-fold GroupKFold by pair_id on rows pre-sorted by
(pair_id, src_word_id) — deterministic folds, no sentence pair ever spans a
train/test boundary. See FROZEN_PROTOCOL.md.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)),
    ])


def sort_order(rows: List[dict]) -> List[int]:
    """Deterministic row order: (pair_id, src_word_id)."""
    return sorted(range(len(rows)),
                  key=lambda i: (int(rows[i]["pair_id"]),
                                 int(rows[i]["src_word_id"])))


def oof_scores(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
               n_folds: int = 5,
               progress: Optional[Callable[[int, int], None]] = None,
               ) -> Tuple[np.ndarray, List[dict]]:
    """Out-of-fold predicted probabilities + per-fold bookkeeping.

    Assumes the caller already applied :func:`sort_order`. Returns
    (scores aligned with rows, fold_info) where fold_info records sizes and
    the group-disjointness invariant actually checked.
    """
    scores = np.full(len(y), np.nan)
    gkf = GroupKFold(n_splits=n_folds)
    info: List[dict] = []
    for k, (tr, te) in enumerate(gkf.split(X, y, groups), 1):
        assert set(groups[tr]).isdisjoint(set(groups[te])), \
            f"fold {k}: a sentence pair spans train/test"
        pipe = build_pipeline()
        pipe.fit(X[tr], y[tr])
        scores[te] = pipe.predict_proba(X[te])[:, 1]
        info.append({"fold": k, "n_train": int(len(tr)), "n_test": int(len(te)),
                     "n_groups_test": int(len(set(groups[te])))})
        if progress:
            progress(k, n_folds)
    assert not np.isnan(scores).any(), "some rows never landed in a test fold"
    return scores, info


def full_fit_coefficients(X: np.ndarray, y: np.ndarray,
                          names: Sequence[str]) -> List[dict]:
    """One full-data refit for reporting standardized coefficients only."""
    pipe = build_pipeline()
    pipe.fit(X, y)
    coefs = pipe.named_steps["lr"].coef_[0]
    order = np.argsort(-np.abs(coefs))
    return [{"feature": names[j], "coef_std": float(coefs[j])} for j in order]
