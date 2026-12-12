# Joint lexical baseline (E8-B, post-hoc; protocol frozen 2026-07-16) — gemma4

n = 17931 words in 1488 pairs; features: neg_log_freq, char_len, n_subwords, rel_pos, sent_len, is_function, pos_n, pos_v, pos_a, pos_d, pos_p, pos_r, pos_m, pos_q, pos_c, pos_u, pos_t, pos_f, pos_OTHER

| predictor | AUC | ΔAUC (attention − predictor) [95% CI] |
|---|---|---|
| attention (E8) | 0.789 | — |
| **joint lexical (OOF)** | **0.744** | **+0.046 [+0.035, +0.057]** sig |
| frequency alone (D6 repro) | 0.692 | +0.097 [+0.086, +0.109] |

Gates: attention-AUC vs downstream.json: **ok**; D6 frequency ΔAUC (source: None): **skipped**.
dead feature column(s) on this population (kept for protocol fidelity): is_function

Single-feature AUCs (oriented):
- neg_log_freq: 0.692
- char_len: 0.678
- n_subwords: 0.572
- rel_pos: 0.546
- sent_len: 0.543
- is_function: 0.500
- pos_n: 0.607
- pos_v: 0.510
- pos_a: 0.509
- pos_d: 0.536
- pos_p: 0.518
- pos_r: 0.501
- pos_m: 0.515
- pos_q: 0.502
- pos_c: 0.502
- pos_u: 0.583
- pos_t: 0.503
- pos_f: 0.507
- pos_OTHER: 0.503

Standardized coefficients (full-data refit, reporting only):
- pos_u: -0.451
- pos_n: +0.287
- char_len: +0.281
- neg_log_freq: +0.248
- pos_d: -0.227
- sent_len: -0.192
- rel_pos: -0.150
- pos_m: +0.145
- pos_a: +0.103
- pos_p: -0.096
- pos_f: -0.081
- pos_OTHER: -0.078
- n_subwords: +0.062
- pos_q: -0.054
- pos_r: +0.042
- pos_t: +0.033
- pos_v: +0.031
- pos_c: +0.028
- is_function: +0.000
