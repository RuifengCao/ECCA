# ECCA paper — figure-generation package

One figure/table per file. Every script is standalone, reads only the on-disk result
files under a results dir (default: the bundled `ECCA_results_bundle`), writes
one PNG into an output dir, and prints the numbers it used (so each figure is
auditable against the paper). No script depends on another.

## Layout
- `figstyle.py`      — shared helpers ONLY (paths, model order/labels, rcParams,
                       a small results-loader). No figure logic lives here.
- `fig_f2_lift_scatter.py`      → F2  Pooled Lift_{1:1} vs Lift_{1:0} (main-text Figure 2)
- `fig_f3_layer_profile.py`     → F3  significant-cell share vs normalized depth
- `fig_f4_delta_auc.py`         → F4  paired ΔAUC over the frequency baseline
- `fig_f5_threshold_sensitivity.py` → F5 binding-expert CI vs quantile (D7)
- `tab_e7_concentration.py`     → T-E7 concentration-profile table (LaTeX fragment;
                                  source: expert_attention.csv, cells with count>=20)
- `build_all.py`     — convenience runner: calls each `fig_*` module's `main()`.

## Usage
```bash
python build_all.py --results /path/to/ECCA_results_bundle --out ../figs
# or one figure:
python fig_f2_lift_scatter.py --results ... --out ../figs
```
Python 3, matplotlib. F2/F3 reproduce the two figures shipped with the pipeline;
this package additionally regenerates F4/F5 for the paper from the same files.
