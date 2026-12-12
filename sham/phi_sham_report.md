# Sham-deletion control (E9-S) — phi

n = 230 cases (excluded: 0 no-candidate, 41 capture, 29 untracked)

| quantity (x10^3) | median | 95% CI |
|---|---|---|
| paired  d_real - d_sham | 0.0 | [0.0, 0.2] |
| real deletion  d_real | 0.4 | [0.0, 1.3] |
| sham deletion  d_sham | 0.0 | [0.0, 0.4] |

paired sign test p = 7.77e-01 (31 ties dropped); sham CI contains zero: True

**PRIMARY (frozen 2026-07-15): mechanical explanation NOT excluded** (paired-median CI lower bound not > 0).

match quality: median |subword-length gap| = 0.0, median |position gap| = 1.0, median candidate-pool size = 14

Consistency note: `real deletion` above re-measures the E9 cases through the same code path; it should be consistent with the published E9 medians (2.3 / 19.6 / 2.2 / 0.4 x10^3 for gptoss / gemma4 / qwen3 / phi).
