# FROZEN DECISION RULE — sham-deletion control (E9-S)

**Frozen: 2026-07-15, before any run of this package on any model.**
Style and spirit mirror the E9 rule frozen 2026-07-05. Nothing below may be
changed after the first GPU run; deviations must be reported as such.

## Case construction (deterministic)

- Cases are the E9 cases: `perturb.make_perturbations` on the same prepared
  study set with the pipeline seed (42), same `omission_mode`,
  `drop_function_words`, and stopwords. One case = one sentence pair, one
  one-to-one source word `w`, whose unique sure target index is `j_real`.
- The sham target `j_sham` is chosen deterministically among target indices
  `j` satisfying **all** of: `j != j_real`; `(w, j)` carries **no sure and no
  possible** link; the token is not punctuation and not empty.
  Selection key, lexicographic minimum:
  `(|subword_len(j) − subword_len(j_real)|, |j − j_real|,
  |char_len(j) − char_len(j_real)|, j)`,
  with subword lengths from the run's own tokenizer
  (`add_special_tokens=False`; character length as fallback).
- Three fresh forward passes per case through `model_io.capture_pair`:
  original, real edit (delete `j_real`), sham edit (delete `j_sham`).
  The measured feature is the pipeline's own peak-incoming binding for `w`
  (`run._peak_binding_for_word`), identical to E8/E9.
- Per case: `d_real = f_orig − f_real`, `d_sham = f_orig − f_sham`,
  `d_paired = d_real − d_sham`.

## Exclusions (dropped AND counted, as in E9)

- `no_sham_candidate` — no target index satisfies the constraints;
- `capture_failed` — any of the three captures returns None;
- `word_untracked` — the feature is None for `w` in any of the three
  captures.

## Verdict statistics (per model; seed 42, n_boot 400)

- **PRIMARY** — the case-level (= pair-level) bootstrap 95% CI of
  `median(d_paired)` lies **above 0**. If it does, the mechanical
  explanation of the E9 drop (deleting the most-attending token guarantees a
  drop) is excluded for that model: the real deletion removes more binding
  than a matched unrelated deletion of the same size at a comparable
  position.
- **COMPANION** — exact two-sided sign test on the nonzero `d_paired`.
- **DESCRIPTIVE (not gating)** — `median(d_sham)` with its bootstrap CI,
  expected to straddle 0; and `median(d_real)` with its CI, which must be
  consistent with the published E9 medians (same cases, same code path) —
  a run whose real-alone median is materially inconsistent with E9 indicates
  an environment difference and is reported as such, not silently accepted.

## Pre-run clarifications (added 2026-07-15, still before any run)

- "Not punctuation" means: not a token whose **every** character belongs to
  the pipeline punctuation set (so multi-character punctuation such as
  ``...`` or ``--`` is also excluded; mixed tokens like ``U.S.`` remain
  eligible).
- The number of exactly-zero paired differences is reported as
  ``paired_n_ties`` (ties are dropped by the sign test, as in E9).
- The runner refuses to be silently incomparable: when the model's E9
  ``perturbation.json`` exists, its ``n_planned`` must equal the rebuilt case
  count; a mismatch triggers a loud warning that corpus/flags differ.

## Reporting

All four models are reported whatever the outcomes; exclusion counts appear
next to `n_cases`; match-quality diagnostics (subword-length gap, position
gap, candidate-pool size) are summarized. If the PRIMARY fails in a model,
the agreed wording downgrade for the paper applies; the numbers are reported
as measured either way.
