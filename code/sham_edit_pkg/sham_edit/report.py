"""report.py — write sham_results.json and sham_report.md for one model."""
from __future__ import annotations

import json
import os
from typing import Dict


def write_reports(out_dir: str, model_key: str, verdict: Dict,
                  exclusions: Dict[str, int], match_summary: Dict,
                  params: Dict) -> str:
    os.makedirs(out_dir, exist_ok=True)
    payload = {"model": model_key, **verdict,
               "exclusions": exclusions, "match_summary": match_summary,
               "params": params}
    jpath = os.path.join(out_dir, "sham_results.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    k = 1e3  # report in x10^3, matching the paper's Table 6 scale
    lines = [
        f"# Sham-deletion control (E9-S) — {model_key}",
        "",
        f"n = {verdict['n_cases']} cases "
        f"(excluded: {exclusions.get('no_sham_candidate', 0)} no-candidate, "
        f"{exclusions.get('capture_failed', 0)} capture, "
        f"{exclusions.get('word_untracked', 0)} untracked)",
        "",
        "| quantity (x10^3) | median | 95% CI |",
        "|---|---|---|",
        (f"| paired  d_real - d_sham | {verdict['paired_median']*k:.1f} "
         f"| [{verdict['paired_ci_lo']*k:.1f}, {verdict['paired_ci_hi']*k:.1f}] |"),
        (f"| real deletion  d_real | {verdict['real_median']*k:.1f} "
         f"| [{verdict['real_ci_lo']*k:.1f}, {verdict['real_ci_hi']*k:.1f}] |"),
        (f"| sham deletion  d_sham | {verdict['sham_median']*k:.1f} "
         f"| [{verdict['sham_ci_lo']*k:.1f}, {verdict['sham_ci_hi']*k:.1f}] |"),
        "",
        f"paired sign test p = {verdict['paired_sign_test_p']:.2e} "
        f"({verdict.get('paired_n_ties', 0)} ties dropped); "
        f"sham CI contains zero: {verdict['sham_ci_contains_zero']}",
        "",
        ("**PRIMARY (frozen 2026-07-15): mechanical explanation "
         + ("EXCLUDED" if verdict["mechanical_excluded"] else "NOT excluded")
         + f"** (paired-median CI lower bound "
           f"{'>' if verdict['mechanical_excluded'] else 'not >'} 0).") ,
        "",
        (f"match quality: median |subword-length gap| = "
         f"{match_summary.get('median_tok_len_gap', float('nan')):.1f}, "
         f"median |position gap| = "
         f"{match_summary.get('median_pos_gap', float('nan')):.1f}, "
         f"median candidate-pool size = "
         f"{match_summary.get('median_n_candidates', float('nan')):.0f}"),
        "",
        ("Consistency note: `real deletion` above re-measures the E9 cases "
         "through the same code path; it should be consistent with the "
         "published E9 medians (2.3 / 19.6 / 2.2 / 0.4 x10^3 for "
         "gptoss / gemma4 / qwen3 / phi)."),
        "",
    ]
    mpath = os.path.join(out_dir, "sham_report.md")
    with open(mpath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return jpath
