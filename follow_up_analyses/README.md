# Follow-up Analyses

This folder contains the standalone CPU-only analysis scripts and saved numerical JSON results for the three **Follow-up analyses** reported in the camera-ready paper (Table 6, §4.2, and §4.3), plus a three-stream verification utility for the §3 pooling invariant. All scripts run on CPU without PyTorch or new model forward passes.

## Scripts and saved results

| Paper location | Analysis | Script | Saved numerical results | Required inputs to re-run |
|---|---|---|---|---|
| **Table 6** (§4.1) | Combined `Joint lexical + f(u)` 5-fold `GroupKFold` AUC, gain over joint lexical alone, and 95% pair-cluster bootstrap CIs (`n=400`, seed `42`) | [`combined_lexical_attention.py`](combined_lexical_attention.py) | [`results/table6_combined_lexical_attention.json`](results/table6_combined_lexical_attention.json) | Per-model `lexical_features.csv` produced by [`../code/baseline_pkg/run_baseline.py`](../code/baseline_pkg/run_baseline.py) |
| **§4.2** | Top-quarter cell overlap (`40%–52%` pooled 1:1, `50%–63%` noncounterpart 1:1 with `ρ = .52–.71`, `19%–32%` counterpart-only 1:1), noncounterpart lift differences (`−.12` to `−.20`, Phi `−.043 [−.091, +.010]`, rest `≤ .03`), 95% CIs, and 200 split-half checks | [`matched_noncounterpart_comparison.py`](matched_noncounterpart_comparison.py) | [`results/matched_noncounterpart/`](results/matched_noncounterpart/) (`gptoss`, `gemma4`, `qwen3`, `phi`) | Cached per-pair `.npz` captures (`captures/<model>/pair_*.npz`) |
| **§4.2** | Share of top-quarter pooled-1:1 cells (on the four-stream common cell set) with `Lift_{1:0} >= 1` (`56%–69%`) and mean `Lift_{1:0}` CI | [`top_d_common_cells.py`](top_d_common_cells.py) | [`results/top_d/`](results/top_d/) (`gptoss`, `gemma4`, `qwen3`, `phi`) | Cached per-pair `.npz` captures (`captures/<model>/pair_*.npz`) |
| **§4.3** | Counterpart-removal read-out drops stratified by whether the deleted counterpart (`52.3% / 55.3% / 36.8% / 31.0%`; median drops `28.3 / 41.3 / 21.3 / 8.1 × 10⁻³`) or another token (`−0.24` to `+0.41 × 10⁻³`) originally supplied the maximum read-out | [`peak_source_deletion_split.py`](peak_source_deletion_split.py) | [`results/e9_peak_split/`](results/e9_peak_split/) (`gptoss`, `gemma4`, `qwen3`, `phi`) | Cached `.npz` captures + [`../sham/`](../sham/) `*_sham_cases.jsonl` (plus `lexical_features.csv` for legacy captures without stored `src_word_id`) |
| **§3** (verification) | Three-stream pooling-invariant residual check (`counterpart_1to1`, `pooled_1to1`, `one_to_zero_1to0`) across all four models | [`verify_pooling_invariant.py`](verify_pooling_invariant.py) | [`../tables/pooling_invariant_residuals.csv`](../tables/pooling_invariant_residuals.csv), [`../tables/pooling_invariant_residuals.json`](../tables/pooling_invariant_residuals.json) | Cached `.npz` captures (`captures/<model>/pair_*.npz` or `captures_<model>.zip`) |

## Usage

```bash
# 1. Table 6: combined lexical + attention read-out f(u)
python3 combined_lexical_attention.py <baseline_outputs_dir> results/table6_combined_lexical_attention.json

# 2a. §4.2: matched noncounterpart comparison, overlap, CIs, and 200 split-half checks
python3 matched_noncounterpart_comparison.py <captures_dir>/<model> results/matched_noncounterpart/<model>_matched.json

# 2b. §4.2: top-25% pooled-1:1 share with Lift_{1:0} >= 1 on the four-stream common cell set
python3 top_d_common_cells.py <captures_dir>/<model> results/top_d/<model>.json

# 3. §4.3: counterpart-removal drops stratified by original peak-attention source (includes offline selftest)
python3 peak_source_deletion_split.py selftest
python3 peak_source_deletion_split.py e9 \
    --captures <captures_dir>/<model> \
    --cases ../sham/<model>_sham_cases.jsonl \
    --features <baseline_outputs_dir>/<model>/lexical_features.csv \
    --out results/e9_peak_split/<model>_e9.json

# 4. §3: three-stream pooling-invariant residual check
python3 verify_pooling_invariant.py \
    --captures-dir <captures_root> \
    --out-csv ../tables/pooling_invariant_residuals.csv \
    --out-json ../tables/pooling_invariant_residuals.json
```

## Field mapping to manuscript numbers (GPT-OSS / Gemma-4 / Qwen3 / Phi)

- **Table 6 (`table6_combined_lexical_attention.json`):**
  - `auc_readout_alone`: `0.792 / 0.789 / 0.720 / 0.717`
  - `auc_lex`: `0.744 / 0.744 / 0.744 / 0.748`
  - `auc_lex_plus_raw`: `0.823 / 0.827 / 0.782 / 0.776`
  - `gain_raw` (`gain_raw_ci`): `+0.079 [+0.072, +0.087]` / `+0.083 [+0.075, +0.091]` / `+0.038 [+0.031, +0.045]` / `+0.028 [+0.023, +0.034]`
- **§4.2 (`matched_noncounterpart/*_matched.json` and `top_d/*.json`):**
  - `comembership_top_quartile.table4_measure_D_vs_O`: `49% / 44% / 40% / 52%` (`40%–52%`)
  - `top_d/*.json -> frac_topD_O_ge1`: `61.5% / 61.7% / 56.0% / 69.0%` (`56%–69%`)
  - `comembership_top_quartile.shared_matched_NC_vs_O`: `58% / 53% / 50% / 63%` (`50%–63%`)
  - `rho_NC_O_matched`: `0.661 / 0.521 / 0.607 / 0.710` (`ρ = .52–.71`)
  - `comembership_top_quartile.counterpart_cells_At_vs_O`: `32% / 26% / 19% / 22%` (`19%–32%`)
  - `gap_top` (`ci95.gap_top`): `−0.117 [−0.146, −0.085]` / `−0.205 [−0.233, −0.175]` / `−0.134 [−0.157, −0.111]` / `−0.043 [−0.091, +0.010]`
  - `split_half.gap_top.frac_below_0`: `1.000 / 1.000 / 1.000 / 0.945` (negative in `200/200` splits for GPT-OSS, Gemma-4, and Qwen3)
  - `gap_rest`: `0.000 / −0.026 / −0.016 / −0.007` (`≤ 0.03` in magnitude in every model)
- **§4.3 (`e9_peak_split/*_e9.json`):**
  - `frac_argmax_in_counterpart`: `52.3% / 55.3% / 36.8% / 31.0%`
  - `strata_argmax_on_counterpart.median_d_total`: `28.3 / 41.3 / 21.3 / 8.1 × 10⁻³`
  - `strata_argmax_elsewhere.median_d_total`: `+0.01 / +0.41 / −0.24 / +0.28 × 10⁻³` (`−0.24` to `+0.41 × 10⁻³`)
