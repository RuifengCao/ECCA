# baseline_pkg — 19-feature joint lexical baseline (E8-B, Table 5)

**Purpose.** E8 shows that the peak-incoming attention read-out separates
one-to-one (1:1) from one-to-zero (1:0) source words (AUC 0.792 / 0.789 /
0.720 / 0.717) against a corpus-frequency baseline (per-model 0.692–0.697).
This package fits a **19-feature joint lexical baseline** — corpus frequency,
character length, subword count, relative sentence position, sentence length,
function-word flag, and coarse POS one-hots — as a no-tuning logistic
regression, scored **out-of-fold with 5 folds grouped by sentence pair**, and
reports the paired ΔAUC (attention − joint lexical) through the pipeline's
pair-cluster-bootstrap machinery (main-text Table 5).

**One-line design.** Same per-word population, same attention feature, same
join keys, same bootstrap as the published D6 analysis — the package calls
`analysis.delta_auc_cluster_bootstrap` with the joint model's out-of-fold
scores where D6 plugged in frequency. Nothing statistical is re-implemented.

## Relationship to the moe_attn pipeline

Imports `moe_attn`: `cache_io.load_capture` streams the E2 capture cache,
and the four D6 helpers (`attach_src_word_ids`, `rank_auc`,
`frequency_features`, `delta_auc_cluster_bootstrap`) are resolved
**pipeline-first with verbatim vendored fallbacks** (`baseline/compat.py`) —
older checkouts predating these helpers still work, and the
runner logs, per function, whether the pipeline's own copy or the vendored
one is in use. The vendored copies are unmodified transcriptions from the
version whose outputs match the published `delta_auc.json`; the consistency
gates arbitrate either way. Everything runs on **CPU** from the existing
capture cache — no model forward passes. Point the package at your checkout
with `--moe-attn-dir` (or `MOE_ATTN_DIR`).

## Built-in consistency gates (run before anything is reported)

1. The recomputed attention AUC on the package's word set must equal the
   published `downstream.json` value for that model (identical inputs ⇒
   identical number).
2. The frequency-vs-attention paired ΔAUC recomputed here must match the D6
   fields already in `downstream.json` (same function, same seed).
A mismatch means the cache/corpus/flags differ from the published run; the
package warns loudly and marks the output accordingly.

## Usage

```bash
pip install -r requirements.txt          # numpy, scikit-learn==1.9.0, jieba

python run_baseline.py \
    --model gptoss \
    --align-dir /path/to/TsinghuaAlignmentEvalSet \
    --output-dir outputs \
    --moe-attn-dir /path/to/moe_attn \
    --model-cache-dir /path/to/hf_cache   # for the subword-count feature

for m in gptoss gemma4 qwen3 phi; do python run_baseline.py --model $m ...; done
```

Flags: `--tokenizer-path` (explicit local tokenizer dir for `n_subwords`;
otherwise the runner tries HF-cache-offline, then the ModelScope snapshot
from the pipeline preset, then online HF — and **drops the feature with a
warning instead of crashing** if all rungs fail), `--no-pos` (drop the
jieba POS one-hots), `--no-subwords` (drop the
tokenizer-based subword count — the other six features remain),
`--folds` (default 5), `--n-boot` (default 400). Dataset flags
(`--dataset-version`, `--omission-mode`, `--target-n`) default to the
pipeline's values; use the same ones as your main run. **Progress** is shown
for capture loading, feature building, and cross-validation (TTY and
log-friendly modes).

Cost: minutes per model on CPU (the heavy part is streaming ~1.5k cached
`.npz` files; captures are consumed one at a time by a single-pass reducer,
so peak memory is one capture plus the ~18k per-word rows — well under a
GB).

## Outputs (per model, under `outputs/tables/<model>/`)

| file | content |
|---|---|
| `lexical_features.csv` | one row per word: keys, token, label, attention feature, every lexical feature, out-of-fold joint score |
| `joint_baseline_results.json` | joint AUC, paired ΔAUC(attention−joint) with 95% CI, the D6 reproduction, single-feature AUCs, standardized coefficients, gate results, protocol params |
| `joint_baseline_report.md` | human-readable summary |

## Interpretation (see FROZEN_PROTOCOL.md)

The protocol (features, model, folds, seeds) was fixed before execution; the
analysis is labeled **post-hoc** in the paper's reporting tiers (protocol
frozen 2026-07-16; Table 5). There is no pass/fail gate — all models are
reported as measured.

## Validation without the cache

`python selftest.py --moe-attn-dir /path/to/moe_attn` runs CPU-only tests:
`rank_auc` parity with scikit-learn's `roc_auc_score`; group integrity of the
folds (no sentence pair ever spans folds); feature determinism; the jieba
span-mapping POS tagger on synthetic pre-tokenized Chinese (skipped with a
notice if jieba is absent); and an end-to-end micro-run on synthetic
captures where the joint model must beat frequency by construction.
