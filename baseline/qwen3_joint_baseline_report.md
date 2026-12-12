# Joint lexical baseline (E8-B, post-hoc; protocol frozen 2026-07-16) — qwen3

n = 17044 words in 1462 pairs; features: neg_log_freq, char_len, n_subwords, rel_pos, sent_len, is_function, pos_n, pos_v, pos_a, pos_d, pos_p, pos_r, pos_m, pos_q, pos_c, pos_u, pos_t, pos_f, pos_OTHER

| predictor | AUC | ΔAUC (attention − predictor) [95% CI] |
|---|---|---|
| attention (E8) | 0.720 | — |
| **joint lexical (OOF)** | **0.744** | **-0.024 [-0.037, -0.010]** n.s. |
| frequency alone (D6 repro) | 0.697 | +0.023 [+0.010, +0.037] |

Gates: attention-AUC vs downstream.json: **ok**; D6 frequency ΔAUC (source: None): **skipped**.
dead feature column(s) on this population (kept for protocol fidelity): is_function

Single-feature AUCs (oriented):
- neg_log_freq: 0.697
- char_len: 0.683
- n_subwords: 0.550
- rel_pos: 0.544
- sent_len: 0.532
- is_function: 0.500
- pos_n: 0.608
- pos_v: 0.511
- pos_a: 0.510
- pos_d: 0.537
- pos_p: 0.518
- pos_r: 0.501
- pos_m: 0.514
- pos_q: 0.502
- pos_c: 0.501
- pos_u: 0.584
- pos_t: 0.503
- pos_f: 0.507
- pos_OTHER: 0.504

Standardized coefficients (full-data refit, reporting only):
- pos_u: -0.439
- char_len: +0.357
- pos_n: +0.279
- neg_log_freq: +0.267
- pos_d: -0.227
- rel_pos: -0.147
- pos_m: +0.143
- sent_len: -0.114
- pos_a: +0.106
- pos_p: -0.092
- pos_f: -0.083
- pos_OTHER: -0.078
- pos_q: -0.059
- pos_r: +0.050
- pos_t: +0.031
- pos_c: +0.029
- pos_v: +0.026
- n_subwords: -0.022
- is_function: +0.000
