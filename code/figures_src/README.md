# ECCA paper — figure-generation package

One figure/table per file. Every script is standalone, reads only the on-disk result
files under a results dir (default: the repository root), writes its output into an
output dir, and prints the numbers it used (so each figure is auditable against the
paper). No script depends on another.

## Layout
- `figstyle.py` — shared helpers ONLY (paths, model order/labels, rcParams, a small
  results-loader). No figure logic lives here.
- `fig_f2_lift_scatter.py` → `F2_lift_scatter.png` (earlier standalone version of
  main-text Figure 2: Pooled `Lift_{1:1}` vs `Lift_{1:0}`)
- `fig_f3_layer_profile.py` → `F3_layer_profile.png` (Supplementary Figure S1:
  significant-cell share vs normalized depth)
- `fig_f4_delta_auc.py` → `F4_delta_auc.png` (paired ΔAUC over the frequency baseline)
- `fig_f5_threshold_sensitivity.py` → `F5_threshold_sensitivity.png` (Supplementary
  Figure S2: binding-expert CI vs quantile, D7)
- `tab_e7_concentration.py` → `T_e7_concentration.tex` (LaTeX fragment; source:
  `expert_attention.csv`, cells with `count >= 20`), and optionally
  `E7_concentration_summary.csv` with `--write-csv`
- `build_all.py` — convenience runner that generates `F2–F5` and
  `T_e7_concentration.tex`.

## Usage
Run all commands below from `code/figures_src/`:
```bash
cd code/figures_src

# Generate F2–F5 and T_e7_concentration.tex:
python build_all.py --results ../.. --out ../../figures

# Separately generate E7_concentration_summary.csv (alongside T_e7_concentration.tex):
python tab_e7_concentration.py --results ../.. --out ../../figures --write-csv

# Or run one figure script individually:
python fig_f5_threshold_sensitivity.py --results ../.. --out ../../figures
```
Python 3, numpy, matplotlib.
