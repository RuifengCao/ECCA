# Manual fidelity check of sampled one-to-zero labels — results

**Tier: post hoc.** The review sheet and sampling manifest in this
directory were generated on 2026-07-25, after all confirmatory analyses
were complete; the completed adjudication was returned on 2026-07-28.
This is the "manual fidelity check of sampled one-to-zero labels (post
hoc)" referenced in the Limitations paragraph of the main text. Legacy
note: the scripts and file names in this directory label the class
`omission`; the manuscript calls it one-to-zero (see
`EXPERIMENT_NAME_CODE_MAP.md`).

**Corpus-redistribution note (ASCII-only).** To avoid redistributing
third-party sentences from the TsinghuaAligner corpus, raw review sheets
quoting Chinese sentences are omitted from this archive and are exactly
regenerable from a local copy of the public corpus with `make_review_sheet.py`
and `sampling_manifest.json`. The complete adjudication is retained in
`omission_review_verdicts.tsv`.

## What was checked

The paper's one-to-zero label means only that the gold alignment records
no target-side counterpart for a source word. "Unaligned" need not mean
"untranslated": the annotation may simply have missed a link. This check
quantifies how often that happens in the exact population the paper
analyzes.

## Sample

250 words drawn (seed 20260717) from the 5,706 one-to-zero words (legacy
label: omission, strict mode) across the 1,492 selected pairs — the same
population every table in the paper analyzes. `sampling_manifest.json`
records the seed, the population and pair counts, and every sampled
(pair_id, word_id); running `make_review_sheet.py` with `--n 250 --seed
20260717` regenerates the identical sheet.

## Adjudication

The sheet was adjudicated by one bilingual (Chinese–English) expert
annotator. The shipped instructions offered a five-way palette
(`true_omission` / `aligner_miss` / `non_compositional` /
`function_word` / `other`); the returned adjudication collapses this to
the binary question that matches the paper's construct: does the target
sentence contain a word-level counterpart that the gold alignment failed
to record (`aligner_miss`), or not (`one-to-zero`)? The three "no
word-level counterpart" sub-cases of the palette (true omission,
non-compositional rendering, function word) are all correct one-to-zero
labels under the paper's operationalization, so the binary verdict is
the measurement-relevant one. The adjudication is retained
here as `omission_review_verdicts.tsv` (idx, pair and word ids,
gold-link count, verdict, note). The full completed sheet — whose rows
quote the corpus's Chinese sentences — was verified field-by-field against the generated sheet
(verdict and note columns added, rows re-sorted by verdict, all other
fields unchanged).

## Results

| Quantity | Value |
|---|---|
| Sampled | 250 |
| Adjudicated | 249 (one item excluded, below) |
| `aligner_miss` | **17/249 = 6.8%** (Wilson 95% CI 4.3%–10.7%) |
| Confirmed `one-to-zero` | **232/249 = 93.2%** (Wilson 95% CI 89.3%–95.7%) |

Machine-readable counts, recomputed directly from the verdicts file,
are in `omission_review_results.json`.

**Excluded item.** Item 133 (pair 21611, source word id 11) was
returned `NA` with the annotator note "Wrong original sentence?": the
source clause states that sugar is being *added* during fermentation
while the target reads "…without adding sugar", so the sentence pair
itself appears corrupted and counterpart existence cannot be
adjudicated. It is
excluded from the denominator and disclosed here.

**Segmentation note.** Five of the 232 confirmed one-to-zero items carry
annotator notes attributing the missing counterpart to corpus word
segmentation rather than to translation (a multi-character word split
into fragments — e.g. a two-character team name, "Spurs", split into
its two characters — leaving the sampled fragment with no counterpart
of its own). The token-level
verdicts stand; the cause is a corpus segmentation artifact, not
omission in translation. In `omission_review_verdicts.tsv`, these five
notes have their CJK spans replaced by "[zh]" for ASCII portability.

**Examples of `aligner_miss`.** Item 18: the target contains "are",
present but unlinked; item 79: "scenario"; item 24: "describes". The
`note` column of the verdicts file records the counterpart the
annotator identified for each of the 17 items.

## Reading of the result

93.2% of the adjudicated one-to-zero labels are confirmed under expert
review. The residual 6.8% mislabeled items have a real target-side
counterpart, so their attention should behave like one-to-one cases;
contamination of this kind pulls the measured one-to-zero stream toward
the one-to-one pattern and therefore attenuates, rather than inflates,
the one-to-one vs. one-to-zero differences the paper reports. This
reading is descriptive and post hoc.

## Files

| File | Status |
|---|---|
| `omission_review_verdicts.tsv` | the adjudication, keyed by (idx, pair_id, src_word_id); CJK spans in five notes replaced by "[zh]" |
| `sampling_manifest.json` | seed / population / per-item selection, frozen |
| `make_review_sheet.py`, `selftest_review.py` | generator and offline self-test (docstrings neutralized; CJK string literals unicode-escaped, behavior identical — self-test re-run 8/8) |
| `omission_review_results.json` | counts and Wilson intervals recomputed from the verdicts file |
| raw sentence sheets (`.csv` / `.md`) | omitted to avoid redistributing third-party corpus text; regenerable from TsinghuaAligner via `make_review_sheet.py` + `sampling_manifest.json` |
