# FROZEN PROTOCOL — joint lexical baseline (E8-B)

**Frozen: 2026-07-16, before any run on any model's cache.** The analysis is
**post-hoc** in the paper's three-tier scheme; this document exists so that
no feature, hyperparameter, or fold choice can be tuned after seeing results.

## Population and pairing

Exactly the published D6 word set per model:
`analysis.attach_src_word_ids(iter_captures(...), study)` rows with class ∈
{one-to-one (package name `direct`), omission}; join key
`(pair_id, src_word_id)`. Gates: the recomputed attention AUC must equal the
model's `downstream.json` value, and the recomputed frequency ΔAUC must
match its D6 fields (same function, seed 42, n_boot 400).

## Features (all deterministic; standardized inside each training fold)

1. `neg_log_freq` — `analysis.frequency_features` (identical to E6/D6:
   −log(corpus_freq+1), Counter over all source tokens).
2. `char_len` — characters in the source token.
3. `n_subwords` — `len(tokenizer.encode(token, add_special_tokens=False))`
   with the model's own tokenizer (hf id read from the capture directory's
   `capability.json`). Dropped under `--no-subwords`.
4. `rel_pos` — `src_word_id / max(1, n_src_tokens − 1)`.
5. `sent_len` — `n_src_tokens`.
6. `is_function` — token ∈ the pipeline's stopword list (`study.stopwords`).
7. Coarse POS one-hots — jieba `posseg` over the joined source sentence,
   mapped back to the corpus tokens by character span (the corpus tokens
   concatenate exactly to the sentence, so spans align); coarse tag = first
   letter of the jieba flag over the frozen list
   `[n, v, a, d, p, r, m, q, c, u, t, f]` + `OTHER`; a token spanning
   several jieba segments takes the tag of the segment covering most of its
   characters (ties → the earlier segment). Dropped under `--no-pos`.

## Model and evaluation

- `sklearn` `LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)`
  inside a `Pipeline` with `StandardScaler` — **no tuning of any kind**.
- **5-fold GroupKFold grouped by `pair_id`** (no sentence pair ever spans a
  train/test boundary). Rows are sorted by `(pair_id, src_word_id)` before
  splitting, so folds are deterministic. The joint score of a word is its
  **out-of-fold** predicted probability.
- Readouts per model, all through the pipeline's own machinery:
  * joint AUC = `rank_auc` of the out-of-fold scores;
  * paired **ΔAUC(attention − joint)** with pair-cluster-bootstrap 95% CI =
    `analysis.delta_auc_cluster_bootstrap(rows, joint_scores, n_boot=400,
    seed=42)`;
  * the frequency reproduction (gate 2);
  * single-feature `rank_auc` per feature (descriptive);
  * standardized coefficients from one full-data refit (reporting only —
    scores stay out-of-fold).
- No pass/fail criterion. All four models are reported as measured.

## Pre-run clarifications (added 2026-07-17, still before any run)

- Gate 2's published D6 fields are read from the deployed layout's
  `tables/<model>/delta_auc.json` (fallback: the same fields merged into
  `downstream.json` by older pipeline versions); the gate additionally
  cross-checks `auc_attention`. Bookkeeping only — the compared quantities
  are unchanged.
- Zero-variance feature columns are detected at run time, warned about,
  listed in the output (`constant_features`), and **retained** — the frozen
  feature list is not edited after the fact. In particular, under the
  published run's `drop_function_words=True` the tracked classes contain no
  stopwords, so `is_function` is expected to be constant (0) by
  construction; it then contributes nothing to the joint model.
- 2026-07-17 (still before any run): the four D6 helpers are resolved
  pipeline-first with verbatim vendored fallbacks (`baseline/compat.py`),
  because deployed checkouts (observed: `moe_attn_v10`) can predate them;
  the substitution is logged per function, the vendored code is an
  unmodified transcription of the version whose outputs match the published
  `delta_auc.json`, and the gates arbitrate bit-for-bit either way.
- 2026-07-17 (still before any completed run): ``is_function`` reads its
  stopword list through a resolution ladder (``study.stopwords`` -> a
  taxonomy default if one exists -> empty set), because a v4.2 deployment
  encodes "punctuation-only function-word test" as ``study.stopwords =
  None``; the resolved origin is logged. On such checkouts the feature is
  constant 0 by construction and is flagged by the constancy detector as
  before. Gate reference files may be read from a separate tree via
  ``--published-dir`` (default: the run's own ``--output-dir``).
- 2026-07-17 (still before any completed run): the ``n_subwords`` tokenizer
  is resolved through a ladder (explicit ``--tokenizer-path`` -> HF cache
  offline -> ModelScope snapshot via the pipeline preset's ``ms_id`` ->
  plain online HF); if every rung fails the feature is **dropped and the run
  continues** (recorded in ``params.no_subwords`` /
  ``params.tokenizer_source``). Motivated by an observed SSL timeout to
  huggingface.co on a box whose weights came via ModelScope. The frozen
  feature list is unchanged whenever a tokenizer is available.
- Gate statuses are reported as ok / failed / **skipped** (published file
  absent), so a missing reference is never conflated with a mismatch.
- The output JSON aliases the joint model's out-of-fold AUC as
  `auc_joint_oof` (the bootstrap helper's generic field name is
  `auc_freq_same_words`).

## Amendments

None permitted after the first run; any deviation must be reported as such.
