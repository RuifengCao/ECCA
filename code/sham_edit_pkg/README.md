# sham_edit — length/position-matched sham-deletion control (E9-S, Table 9 Panel B)

**Purpose.** The E9 counterpart-removal intervention deletes the aligned target
word of a one-to-one (1:1) source word and measures the drop in that source
word's peak incoming attention read-out. To test whether the drop reflects
removal of the aligned counterpart rather than a generic effect of deleting a
target token, this package runs a matched control: for the **same source word
in the same sentence pair**, it deletes instead an unaligned target word with
**no alignment to that source word**, matched on subword length and position,
and measures the same read-out (main-text Table 9, Panel B).

**Design in one line.** Same 300 cases per model as E9 (same corpus walk,
same seed), three fresh forward passes per case — original, real edit, sham
edit — through the *identical* capture and measurement code path
(`model_io.capture_pair` + the E8/E9 peak-incoming feature), and a paired
per-case contrast Δreal − Δsham under a decision rule frozen **before any
run** (see `FROZEN_DECISION_RULE.md`).

## Relationship to the moe_attn pipeline

This package does **not** duplicate pipeline code. It imports `moe_attn`
(perturb, model_io, analysis, taxonomy, run) and adds only what is new:
sham-target selection, the paired statistics, progress display, and reports.
Point it at your `moe_attn` checkout with `--moe-attn-dir` (or the
`MOE_ATTN_DIR` environment variable).

Because the case set is rebuilt with `perturb.make_perturbations` under the
same seed (42) and the same study preparation (`run.stage_e0_prepare`), the
cases are the *same* pairs and words E9 used. The re-measured real-edit
median therefore doubles as a **free consistency check** against the
published E9 medians (2.3 / 19.6 / 2.2 / 0.4, ×10³).

## Usage

```bash
# one model; same flags/environment as your E9 run
python run_sham.py \
    --model gptoss \
    --align-dir /path/to/TsinghuaAlignmentEvalSet \
    --output-dir outputs \
    --moe-attn-dir /path/to/moe_attn

# all four (sequentially)
for m in gptoss gemma4 qwen3 phi; do
    python run_sham.py --model $m --align-dir ... --output-dir outputs \
        --moe-attn-dir ... ; done
```

Useful flags: `--device`, `--precision`, `--source`, `--model-cache-dir`,
`--seq-len-cap`, `--dataset-version` — all passed through to the pipeline
`Config` with the same defaults as `run.py`, so a plain invocation reproduces
the E9 environment. `--subset` (default: the pipeline's
`perturbation_subset`, 300) caps the number of cases; `--n-boot` (default
400) sets the bootstrap.

**Progress** is printed per case with percentage, elapsed time, and ETA (and
is log-friendly: full lines every 10 cases when stdout is not a TTY).

**Resumability**: per-case records are appended to
`outputs/tables/<model>/sham_cases.jsonl` as they finish; re-running skips
completed pair ids and recomputes the statistics from the full file, so an
interrupted run loses at most one case.

## Cost

Three forward passes per case (original / real edit / sham edit), ~300 cases
per model — about 1.5× the E9 run per model. The original-pair captures are
re-run rather than read from the E2 cache so that all three measurements
share one code path and one numerical environment.

## Outputs (per model, under `outputs/tables/<model>/`)

| file | content |
|---|---|
| `sham_cases.jsonl` | one JSON per case: pair id, source word, real/sham deleted words and indices, subword lengths, match diagnostics, the three features (f_orig, f_real, f_sham), Δreal, Δsham, Δreal−Δsham |
| `sham_results.json` | frozen-rule verdict: paired median CI, sign test, sham-alone and real-alone medians with CIs, exclusion accounting, parameters |
| `sham_report.md` | human-readable summary table + the verdict sentence |

## Interpretation (pre-specified decision rule)

- Under the pre-frozen rule (`FROZEN_DECISION_RULE.md`, frozen 2026-07-15),
  counterpart deletion reduces the read-out more than matched sham deletion
  when the 95% bootstrap CI of the median paired difference (Δreal − Δsham)
  lies above zero. The sham-alone median CI is also reported descriptively.
- All four models are reported as measured in main-text Table 9, Panel B
  (GPT-OSS, Gemma-4, and Qwen3 meet the criterion; in Phi, the median paired
  difference is zero, 95% CI [0.0, 0.2] in units of 10⁻³, *p* = .777).

## Validation without a GPU

`python selftest.py --moe-attn-dir /path/to/moe_attn` runs the CPU-only test
suite: the sham deletion's link-remapping is checked for **field-by-field
equivalence** with the pipeline's own `perturb.direct_to_omission` on the
case where they must coincide; the matcher's constraints, determinism and
preference order are exercised on synthetic pairs; the paired statistics are
checked on synthetic data with known answers; the progress printer is
smoke-tested. No torch, no model downloads.
