# Joint lexical baseline (E8-B, post-hoc; protocol frozen 2026-07-16) — gptoss

n = 17709 words in 1483 pairs; features: neg_log_freq, char_len, n_subwords, rel_pos, sent_len, is_function, pos_n, pos_v, pos_a, pos_d, pos_p, pos_r, pos_m, pos_q, pos_c, pos_u, pos_t, pos_f, pos_OTHER

| predictor | AUC | ΔAUC (attention − predictor) [95% CI] |
|---|---|---|
| attention (E8) | 0.792 | — |
| **joint lexical (OOF)** | **0.744** | **+0.047 [+0.038, +0.057]** sig |
| frequency alone (D6 repro) | 0.694 | +0.098 [+0.088, +0.109] |

Gates: attention-AUC vs downstream.json: **ok**; D6 frequency ΔAUC (source: None): **skipped**.
dead feature column(s) on this population (kept for protocol fidelity): is_function

Single-feature AUCs (oriented):
- neg_log_freq: 0.694
- char_len: 0.680
- n_subwords: 0.605
- rel_pos: 0.546
- sent_len: 0.539
- is_function: 0.500
- pos_n: 0.606
- pos_v: 0.510
- pos_a: 0.510
- pos_d: 0.536
- pos_p: 0.518
- pos_r: 0.500
- pos_m: 0.515
- pos_q: 0.502
- pos_c: 0.502
- pos_u: 0.584
- pos_t: 0.503
- pos_f: 0.507
- pos_OTHER: 0.504

Standardized coefficients (full-data refit, reporting only):
- pos_u: -0.454
- char_len: +0.328
- pos_n: +0.277
- pos_d: -0.227
- neg_log_freq: +0.209
- sent_len: -0.160
- pos_m: +0.150
- rel_pos: -0.149
- pos_a: +0.105
- pos_p: -0.093
- n_subwords: +0.092
- pos_f: -0.079
- pos_OTHER: -0.067
- pos_q: -0.053
- pos_r: +0.042
- pos_t: +0.041
- pos_c: +0.029
- pos_v: +0.029
- is_function: +0.000
