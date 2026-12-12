# Experiment Name ↔ Internal Code Map

The paper's prose refers to experiments by descriptive name; the pre-capture timestamped plan, frozen protocols, and code/result files in this supplementary archive use the internal codes below.

| Code | Paper name | Tier | Reported in camera-ready paper | Primary artifact in this archive |
|---|---|---|---|---|
| E0 | Balanced pair sampling and alignment taxonomy | pre-registered pipeline | §3 (Table 1) | `captures/<m>/capability.json`, `omission_review/sampling_manifest.json` |
| E3/E4 | Span localization controls (random same-size, position-matched), BH-FDR cell significance, expert-label permutation, and count–lift check | pre-registered | §4.1 (Tables 3–4; Supp. Fig. S1) | `tables/ai_m3_absolute_shares_cis.json`, `tables/<m>/controls.json`, `tables/<m>/per_cell_significance.csv` |
| E5 | Pre-registered test of disengagement | **pre-registered** | §4.2 (Figure 2, Table 7) | `tables/<m>/omission_vs_direct.json`, `tables/<m>/expert_direct.csv`, `tables/<m>/expert_omission.csv` |
| E6 | Corpus-frequency baseline | pre-registered | §3, §4.1 (Table 5) | `tables/<m>/downstream.json`, `baseline/<m>_joint_baseline_results.json` |
| E7 | Cross-model Gini concentration and lift distribution | post hoc (descriptive) | §4.2 (Table 8) | `tables/cross_model_summary.csv`, `figures/E7_concentration_summary.csv` |
| E8 | Word-level peak-attention read-out `f(u)` (1:1 vs. 1:0) | pre-planned | §4.1 (Table 5) | `tables/<m>/downstream.json` |
| E8-B | 19-feature joint lexical baseline and combined `lexical + f(u)` check | **post hoc** (protocol frozen 2026-07-16) | §4.1 (Tables 5–6) | `baseline/<m>_joint_baseline_results.json`, `baseline/E8B_joint_baseline_summary.json` |
| E9 | Counterpart-removal intervention | **pre-frozen** (rule frozen 2026-07-05) | §4.3 (Table 9) | `tables/<m>/perturbation.json`, `tables/E9_perturbation_real_results.json` |
| E9-S | Matched sham deletion control | **pre-frozen** (rule frozen 2026-07-15) | §4.3 (Table 9) | `sham/<m>_sham_results.json`, `sham/E9S_sham_results.json` |
| D6 | Paired ΔAUC inference (pair-cluster bootstrap) | post hoc (on pre-planned E8 vs. E6 and E8-B) | §4.1 (Tables 5–6) | `tables/D6_D10_real_results.json`, `baseline/E8B_joint_baseline_summary.json` |
| D7 | Threshold-sensitivity check (top 50%/25%/10% cutoffs) | post hoc | §4.2 (summary); Supp. Fig. S2 & Table S1 | `tables/D7_threshold_sensitivity_real.csv`, `tables/<m>/threshold_sensitivity.csv` |
| D10 | Held-out operating-point analysis | post hoc | §5 (summary); Supp. Table S2 | `tables/<m>/operating_points.csv`, `tables/D6_D10_real_results.json` |
| D11 | Bilingual worked example (TsinghuaAligner Pair `#18862`) | post hoc (fixed selection rule) | §3.2 (Figure 1B) & `worked_example/` | `worked_example/pair_18862_perword_readings.json` |

**Naming note (traceability):** The pre-capture plan refers to E9 as "causal perturbation" and to E5 as the "gatekeeper" test. The published manuscript uses "counterpart-removal intervention" (E9) and "pre-registered test of disengagement" (E5) to keep mechanism-boundary language precise; the decision rules, freeze dates (`2026-07-05` for E9, `2026-07-15` for E9-S, `2026-07-16` for E8-B), primary verdicts, and all numeric results are unchanged. Likewise, code and data columns name the two alignment classes `direct` and `omission`, corresponding to **one-to-one (1:1)** and **one-to-zero (1:0)** correspondence in the paper.

**Class-definition note:** A source word is labeled `1:0` (`omission` in code/CSV files) if and only if the gold word alignment records **no sure and no possible** target-side link (no annotated word-level counterpart); this is an alignment-layer property rather than a semantic judgment that the concept is absent from the translation.
