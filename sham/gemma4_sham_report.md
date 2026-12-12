# Sham-deletion control (E9-S) — gemma4

n = 265 cases (excluded: 0 no-candidate, 2 capture, 33 untracked)

| quantity (x10^3) | median | 95% CI |
|---|---|---|
| paired  d_real - d_sham | 9.7 | [6.1, 15.7] |
| real deletion  d_real | 20.2 | [15.5, 24.9] |
| sham deletion  d_sham | 1.3 | [0.3, 2.7] |

paired sign test p = 3.82e-08 (4 ties dropped); sham CI contains zero: False

**PRIMARY (frozen 2026-07-15): mechanical explanation EXCLUDED** (paired-median CI lower bound > 0).

match quality: median |subword-length gap| = 0.0, median |position gap| = 1.0, median candidate-pool size = 15

Consistency note: `real deletion` above re-measures the E9 cases through the same code path; it should be consistent with the published E9 medians (2.3 / 19.6 / 2.2 / 0.4 x10^3 for gptoss / gemma4 / qwen3 / phi).
