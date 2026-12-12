"""Run every ECCA figure script (each still runnable on its own).

Imports each ``fig_*`` module and calls its ``main()``; per-figure CLI flags are
shared via ``figstyle.parse_args``, so pass ``--results``/``--out`` here and they
reach every figure through ``sys.argv``.
"""
import fig_f2_lift_scatter
import fig_f3_layer_profile
import fig_f4_delta_auc
import fig_f5_threshold_sensitivity
import tab_e7_concentration

FIGURES = [fig_f2_lift_scatter, fig_f3_layer_profile,
           fig_f4_delta_auc, fig_f5_threshold_sensitivity,
           tab_e7_concentration]


def main() -> None:
    for mod in FIGURES:
        print(f"\n=== {mod.__name__} ===")
        mod.main()


if __name__ == "__main__":
    main()
