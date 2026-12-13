"""stats.py — the frozen verdict statistics for the sham control.

Pure numpy + stdlib. The bootstrap mirrors the pipeline's case-level (= pair-
level, one case per pair) resampling with ``np.random.default_rng(seed)``;
the sign test is the exact two-sided binomial. See FROZEN_DECISION_RULE.md.
"""
from __future__ import annotations

from math import comb
from typing import Dict, List, Sequence

import numpy as np


def bootstrap_median_ci(vals: Sequence[float], n_boot: int = 400,
                        seed: int = 42) -> Dict[str, float]:
    """Median with case-level bootstrap 95% CI (percentile 2.5/97.5)."""
    a = np.asarray(list(vals), dtype=float)
    if a.size == 0:
        return {"median": float("nan"), "ci_lo": float("nan"),
                "ci_hi": float("nan")}
    rng = np.random.default_rng(seed)
    meds = np.empty(n_boot)
    n = a.size
    for b in range(n_boot):
        meds[b] = np.median(a[rng.integers(0, n, size=n)])
    return {"median": float(np.median(a)),
            "ci_lo": float(np.percentile(meds, 2.5)),
            "ci_hi": float(np.percentile(meds, 97.5))}


def sign_test_p(vals: Sequence[float]) -> float:
    """Exact two-sided sign test on the nonzero entries (ties dropped)."""
    signs = [v for v in vals if v != 0.0]
    n = len(signs)
    if n == 0:
        return 1.0
    k = sum(1 for v in signs if v > 0)
    m = min(k, n - k)
    tail = sum(comb(n, i) for i in range(m + 1)) / (2.0 ** n)
    return float(min(1.0, 2.0 * tail))


def paired_verdict(d_real: List[float], d_sham: List[float],
                   n_boot: int = 400, seed: int = 42) -> Dict:
    """Apply the frozen rule to per-case (d_real, d_sham) lists (same order).

    PRIMARY: bootstrap 95% CI of median(d_real - d_sham) lies above 0.
    COMPANION: exact sign test on the nonzero paired differences.
    DESCRIPTIVE: sham-alone and real-alone medians with CIs.
    """
    assert len(d_real) == len(d_sham), "paired lists must align case-by-case"
    paired = [r - s for r, s in zip(d_real, d_sham)]
    P = bootstrap_median_ci(paired, n_boot, seed)
    R = bootstrap_median_ci(d_real, n_boot, seed)
    S = bootstrap_median_ci(d_sham, n_boot, seed)
    return {
        "n_cases": len(paired),
        "paired_median": P["median"], "paired_ci_lo": P["ci_lo"],
        "paired_ci_hi": P["ci_hi"],
        "paired_sign_test_p": sign_test_p(paired),
        "paired_n_ties": int(sum(1 for v in paired if v == 0.0)),
        "real_median": R["median"], "real_ci_lo": R["ci_lo"],
        "real_ci_hi": R["ci_hi"],
        "sham_median": S["median"], "sham_ci_lo": S["ci_lo"],
        "sham_ci_hi": S["ci_hi"],
        "sham_ci_contains_zero": bool(S["ci_lo"] <= 0.0 <= S["ci_hi"]),
        "mechanical_excluded": bool(P["ci_lo"] > 0.0),
        "n_boot": int(n_boot), "seed": int(seed),
    }
