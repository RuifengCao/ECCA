# Sham-deletion control (E9-S) — qwen3

n = 261 cases (excluded: 0 no-candidate, 7 capture, 32 untracked)

| quantity (x10^3) | median | 95% CI |
|---|---|---|
| paired  d_real - d_sham | 1.4 | [0.1, 2.9] |
| real deletion  d_real | 2.1 | [1.2, 3.8] |
| sham deletion  d_sham | 0.2 | [-0.1, 0.6] |

paired sign test p = 5.38e-03 (10 ties dropped); sham CI contains zero: True

**PRIMARY (frozen 2026-07-15): mechanical explanation EXCLUDED** (paired-median CI lower bound > 0).

match quality: median |subword-length gap| = 0.0, median |position gap| = 1.0, median candidate-pool size = 15

Consistency note: `real deletion` above re-measures the E9 cases through the same code path; it should be consistent with the published E9 medians (2.3 / 19.6 / 2.2 / 0.4 x10^3 for gptoss / gemma4 / qwen3 / phi).
