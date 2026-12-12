# Joint lexical baseline (E8-B, post-hoc; protocol frozen 2026-07-16) — phi

n = 12629 words in 1258 pairs; features: neg_log_freq, char_len, n_subwords, rel_pos, sent_len, is_function, pos_n, pos_v, pos_a, pos_d, pos_p, pos_r, pos_m, pos_q, pos_c, pos_u, pos_t, pos_f, pos_OTHER

| predictor | AUC | ΔAUC (attention − predictor) [95% CI] |
|---|---|---|
| attention (E8) | 0.717 | — |
| **joint lexical (OOF)** | **0.748** | **-0.031 [-0.043, -0.020]** n.s. |
| frequency alone (D6 repro) | 0.693 | +0.024 [+0.012, +0.036] |

Gates: attention-AUC vs downstream.json: **ok**; D6 frequency ΔAUC (source: downstream.json): **ok**.
dead feature column(s) on this population (kept for protocol fidelity): is_function

Single-feature AUCs (oriented):
- neg_log_freq: 0.693
- char_len: 0.680
- n_subwords: 0.676
- rel_pos: 0.543
- sent_len: 0.537
- is_function: 0.500
- pos_n: 0.605
- pos_v: 0.513
- pos_a: 0.509
- pos_d: 0.540
- pos_p: 0.518
- pos_r: 0.506
- pos_m: 0.515
- pos_q: 0.502
- pos_c: 0.503
- pos_u: 0.585
- pos_t: 0.502
- pos_f: 0.506
- pos_OTHER: 0.505

Standardized coefficients (full-data refit, reporting only):
- pos_u: -0.486
- char_len: +0.343
- pos_n: +0.267
- pos_d: -0.240
- n_subwords: +0.202
- pos_m: +0.166
- rel_pos: -0.134
- neg_log_freq: +0.118
- sent_len: -0.105
- pos_p: -0.097
- pos_a: +0.093
- pos_r: +0.079
- pos_f: -0.074
- pos_q: -0.054
- pos_OTHER: -0.043
- pos_v: +0.037
- pos_t: +0.027
- pos_c: +0.013
- is_function: +0.000
