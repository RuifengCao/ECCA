# Expert-Conditioned Cross-Lingual Concept Attention in MoE LLMs — Experiment Plan (Updated, English)

> **Archival Note (Camera-Ready Supplement):** This document preserves the pre-capture experimental design and analysis specification written before executing the GPU forward passes, together with the pre-frozen E9 decision-rule annotation (`2026-07-05`). Three differences between initial planning options below and the final published four-model study are documented in Section 3 of the main paper: (1) `Mixtral-8x7B` was retained as an optional fifth code preset with an OOM fallback ladder (`moe_attn/presets.py`), whereas empirical evaluation covers the four models captured end-to-end (`GPT-OSS-20B`, `Gemma-4-26B-A4B`, `Qwen3-30B-A3B`, `Phi-3.5-MoE`); (2) tracked `1:1` and `1:0` words were extracted directly from gold alignment links without applying a separate linguistic content-word filter (`is_function` is instead included in the 19-feature joint lexical baseline E8-B); and (3) the non-attention baseline (E6) uses corpus word frequency (`-log freq`).

> **Status: the design below is fully implemented** (package `moe_attn/`, 19 modules, 163 torch-free self-tests passing; §8 is the as-built inventory, §12 the implementation status). The reader/metric/statistics have been verified against the **real** TsinghuaAligner corpus; only the GPU forward stages (E1/E2/E9) require an on-device GPU run.
> **Scope is locked:** ① main line = concept attention `c[t]` from a target token to its gold-aligned source; ② **use only the TsinghuaAligner gold Chinese–English word-alignment corpus (40,715 pairs)**, no longer the 80 metaphor pairs; ③ study only **omission** and **direct 1-to-1** (the corpus annotates correspondence, not translation method, so "indirect" is dropped; the two classes are auto-derived from sure links); ④ **soft (router-weighted) assignment + sum over heads**; ⑤ **the expert-knockout experiment (former E7) is removed**; ⑥ **causal input perturbation is kept as a formal experiment (E9)**; ⑦ **omission is strict first (no sure link), relaxed (include possible-only) only if too few**; ⑧ **N is adaptive: if omission is plentiful, N≈1,500 balanced; if not, set N by the obtainable omission count, still balanced**; ⑨ **if Mixtral OOMs, work down a ladder (bf16 → 4-bit → CPU offload → shorter seq / smaller N) to make it run rather than dropping it**.
> Runtime: **RTX PRO 6000 (96 GB, Blackwell sm_120) single GPU + 120 GB RAM + Xeon Platinum 8470Q**. The plan is optimized for this (§6).

---

## 0. Verdict and one-line positioning

- **Feasible, with a clear gap to claim.** Papers citing TsinghuaAligner are all on the "NMT attention ↔ word alignment" line (dense, pre-LLM: Tu et al. 2016's SAER, Li et al. 2019, Ding et al. 2019 saliency, Mask-Align); the work closest to our models, **"Multilingual Routing in Mixture-of-Experts" (arXiv:2510.04694)**, studies exactly Qwen3-30B-A3B / Phi-3.5-MoE / GPT-OSS-20B but analyzes only **routing distributions** and **does not touch attention**; XICI (arXiv:2603.17102) localizes knowledge experts via cross-lingual inconsistency, again without alignment or attention.
- **Novelty triangle = (MoE expert routing) × (attention) × (gold word alignment / omission-vs-direct).** Their intersection is empty in the literature.
- **Core construct (your "expert denominator"):** treat an expert as a **grouping label** on tokens; with a **local (expert) denominator** and a **global denominator**, obtain each expert's share of attention on cross-lingual correspondence (ConceptShare) and its specificity (Lift).
- **The question:** in sparse MoE LLMs, is **cross-lingual concept binding** (a target token attending to its gold-aligned source) a **function of expert routing**? Are there experts specialized for faithful 1:1 correspondence; **is omission the absence of this binding at the expert level**, and can it predict dropped content?

---

## 1. Background, gap, and differentiation

**Conceptual premise:** all five are FFN-MoE; attention lives in the shared self-attention sublayer, experts are parallel MLPs in the FFN sublayer — **experts have no attention of their own**. Operationalization: attention is computed first → produces `h_mid` → the router uses `h_mid` to pick experts, so "which expert a token routes to" is set by its **post-attention** hidden state, making it coherent to group a **target token's attention by its routed expert**.

| Line | Representative | What it does | Our difference |
|---|---|---|---|
| NMT attention↔alignment (cites TsinghuaAligner) | Tu 2016 (SAER), Li 2019, Ding 2019, Mask-Align | dense single model; attention vs gold alignment | move it into a **sparse MoE LLM**, **condition on experts** |
| MoE multilingual routing (same models) | **2510.04694** | only **routing distributions** (language-specific/shared experts, layer profile, router entropy) | we measure **what routed tokens attend to**, anchored by **gold alignment** |
| MoE cross-lingual localization | XICI 2603.17102 | contrast routing via cross-lingual knowledge inconsistency | we use **alignment + attention** to localize **correspondence binding**, with **omission** as the behavioral target |

> Related work must cite 2510.04694 and distinguish: "it is which experts fire; we are whether those experts' tokens actually look at their cross-lingual counterpart."

---

## 2. Core construct: Expert-Conditioned Cross-lingual Concept Attention (ECCA)

### 2.1 Notation (analysable layer L = has both softmax attention and MoE routing)
For each target token t (inside the English target T):
- attention row `a_L[t, j]` (weight on source/prefix position j; **summed over heads**).
- **gold alignment set** `A(t)`: the model-subword positions of the Chinese word(s) t's English word is gold-aligned to (projection, §3.3).
- **concept attention mass (main line)** `c[t] = Σ_{j∈A(t)} a_L[t, j]`.
- **total attention mass (denominator, sink-aware)** `s[t] = Σ_{j∈valid causal keys} a_L[t, j]` (ordinary softmax = 1; **< 1 for GPT-OSS** due to sinks → denominator uses the sum over real positions with the sink removed; always the empirical row-sum).
- routing: top-k expert set `E_t`, softmax-after-topk weights `w_{t,e}`.

### 2.2 Local (expert) denominator / global denominator (soft assignment primary)
```
ConceptShare(L,e)      = ( Σ_t w_{t,e}·c[t] ) / ( Σ_t w_{t,e}·s[t] )   # local (expert) denominator
ConceptShare_global(L) = ( Σ_t c[t] )          / ( Σ_t s[t] )          # global denominator
Lift(L,e) = ConceptShare(L,e) / ConceptShare_global(L)
```
`Lift>1` = a **concept-attention expert**. **Consistency invariant** (unit test): weighting each `ConceptShare(L,e)` by router weight, the weighted average must exactly recover `ConceptShare_global(L)`.

### 2.3 Measuring omission (source-anchored view, same quantity as the main line)
An omitted source concept **has no aligned target**, so there is no "target token → aligned source" to measure. We view the same `a_L[t,j]` from the **source-word** side: for a source content word `w_s` (subword set `Span(w_s)`),
```
a[t, w_s] = Σ_{j∈Span(w_s)} a_L[t, j]
CS(L,e,w_s) = ( Σ_t w_{t,e}·a[t,w_s] ) / ( Σ_t w_{t,e}·s[t] )
Lift(L,e,w_s) = CS(L,e,w_s) / CS_global(L,w_s)
```
- **direct 1:1** (`w_s↔w_t`): `Σ_t` is dominated by `w_t`'s tokens → CS measures "which expert's tokens bind to `w_s`," peaking at the counterpart's expert.
- **omission** (`w_s` with no sure alignment): no counterpart → CS measures the target region's **residual** attention to the dropped concept.
- This is the **same attention values** as §2.1, just aggregated per target token (direct) or per source word (both) — consistent.

### 2.4 Core contrast (where the main conclusion lives)
Aggregate by class: `Lift_direct(L,e)` (pool direct source words), `Lift_omission(L,e)` (pool omission source words).
> **Main hypothesis:** experts with high `Lift_direct` ("binding experts") have low `Lift_omission` (even <1) — i.e., the cross-lingual binding is **alignment-faithful**, and omission = the absence of this binding at the expert level. This is falsifiable and is attention-side evidence orthogonal to 2510.04694 (routing only).

---

## 3. Data: TsinghuaAligner gold alignment (only this dataset)

### 3.1 The corpus
**40,715 manually word-aligned Chinese–English pairs** (v2; v1=900=dev+test are its first 900). Each gold link is `j:i/c`: `j`=source word, `i`=target word (both **1-based**), `c=1` **sure** / `c=0` **possible**; a source word may carry several links (one-to-many). The gold `.wa` has **only binary sure/possible confidence — no real-valued posteriors** (posteriors come only from the *aligner* `--posterior 1`, in Moses `j-i/prob`, unused here). Large enough for per-(layer,expert) estimates on 128-expert models.

### 3.2 Auto-deriving the two classes (replaces manual translation-method labels)
The corpus labels correspondence (links), not translation method. We derive **only two classes from alignment structure**, per **source content word** `w_s` (segment + POS-filter out function words):
- **Direct 1-to-1**: `w_s` has a **sure 1:1** link to a single target word.
- **Omission**: `w_s` has **no sure link** (null-aligned; gradable: no links at all / only possible).
> **E0 must first audit the omission class size**: in formal register, content-word omission may be uncommon. If too rare, fallbacks: (a) relax "omission" to "no sure link" including possible-only; (b) include all null-aligned tokens (with POS noted); (c) accept class imbalance and use weighted/stratified methods. Measure first, then decide.

### 3.3 Word-alignment → subword projection (per model)
1. Encode the Chinese source S and English target T separately with **that model's tokenizer**, taking `offset_mapping`.
2. Map gold words → character spans (via corpus segmentation/word indices) → subword indices.
3. A gold link `(zh-word_i↔en-word_j)` → `(subwords(zh-word_i)↔subwords(en-word_j))`; target subword t (in en-word_j): `A(t)` = union of subwords of all zh-words aligned to en-word_j; mark null-aligned source spans.
> Chinese segmentation vs tokenizer mismatch is a noise source → **align Chinese at the character level then aggregate**; report projection consistency.

### 3.4 Prompt construction (teacher-forced bilingual, decoder-only)
A causal model needs the source first for the target to look back. Template (example): `Translate the following Chinese into English:\n{Chinese S}\nEnglish: {reference English T}`. **Feed the reference T (teacher forcing)** so alignment matches the gold T; one forward takes `a[t∈T, j∈S]`.

### 3.5 Sampling and power
Stratified-sample from the 40,715, balanced by **the two classes** (gold has no posterior, so the confidence grade is **sure/possible**, i.e. strict/relaxed omission). **N is set by the obtainable omission count (decision 4).**

> **Real-data audit (full v2, 40,713 usable pairs):** strict omission = **128,697 words / 29,819 pairs**; direct (mutual 1:1) = 318,814 words / 40,149 pairs; relaxed omission = 329,862 words. The earlier worry that omission is rare in formal register is **refuted by the data** — strict omission is abundant, so sampling resolves to **N=1,500 balanced (750 omission-pairs + 750 direct-pairs), STRICT mode, no relaxation needed**.
1. E0 first counts **strict-omission (no sure link)** instances `n_om` (decision 1).
2. **If `n_om` is plentiful** (can support 750 omission + 750 direct) → **N≈1,500, two classes each half**.
3. **If `n_om` is short** → first **relax omission** (include possible-only) and recount; if still short, **N = 2·n_om, each half** (sample direct to match the omission count).
4. Floor: if `n_om` is very small (e.g. <100), the 8/16-expert models (Mixtral/Phi) carry the omission conclusions while the 128-expert models (Gemma/Qwen3) support only the direct-side and aggregate claims — stated honestly in §9.
Goal: even for 128-expert models, push per-(layer,expert) counts toward the **tens to hundreds** (the old plan had 1–2).

---

## 4. Models, analysable layers, and precision/VRAM (hardware up front)

**Analysable layer = softmax-attention layer ∩ MoE-routing layer** (E1 measures first; confirm >0). The precision policy is the core of the compute optimization (§6): **GPT-OSS uses native MXFP4, the rest are all bf16, no BnB 4-bit.**

| Model | Total params | bf16 VRAM | Chosen precision | Analysable / attention | Key constraints |
|---|---|---|---|---|---|
| **GPT-OSS-20B** | 20.9B | — | **native MXFP4 (~13–16 GB)** | 32 experts top-4; full/sliding + **sink** | denominator removes sink; MXFP4+eager to confirm on-device; **cheapest, run first** |
| **Gemma 4 26B-A4B** | 25.9B | ~52 GB | **bf16** | 128 experts top-8; local+global softmax | needs `experts_implementation="eager"` (fixed); multimodal wrapper |
| **Qwen3-30B-A3B** | 30.5B | ~61 GB | **bf16** | 128 experts top-8; full attention | custom router (raw Parameter) detection fixed; supports mixed dense/sparse layers (per-layer) |
| **Phi-3.5-MoE** | 41.9B | ~84 GB | **bf16** | 16 experts top-2; standard (LongRoPE) | remote code imports flash_attn even under eager → use the stub script |
| **Mixtral-8x7B** | 46.7B | **~93 GB** | **bf16; ladder on OOM** | 8 experts top-2; standard + sliding | **93/96 GB is tight**; inference no_grad + short seq + concept-slice-only storage, **try bf16 first**; on OOM follow the §6 ladder (4-bit → CPU offload → shorter seq / smaller N) to **make it run** |

**Common:** `attn_implementation="eager"` + `output_attentions=True` (flash-attn off); routing via a uniform router-module forward hook (handles the new custom routers by picking the output tensor whose last dim == n_experts). `experts_implementation="eager"` is passed **for MoE only** (`num_experts>1`), strictly separated from dense.

---

## 5. Experiment roadmap (E0–E9; E9 is causation, formally included)

> Arc: **observation (E3) → validation (E4,E5,E6) → causation (E9) → universalization (E7) → application (E8)**. **The former E7 expert-knockout is removed;** causation is now carried by **input perturbation E9 (formally included)** — all-model, input-only, no knockout reliability problem.

**E0 — Data and gold alignment** (how the two classes are derived from alignment, how to project to subwords, whether omission has enough samples) → `pairs_aligned.jsonl` + `labels.csv` + omission-size audit.

**E1 — Capability probe** (per-model analysable layers, `n_experts/top_k/sink`) → `capability.json`; **run first, confirm >0**.

**E2 — Joint capture (Phase 1, the only expensive forward):** one forward per pair with `output_attentions=True` + router hooks; store only **concept-relevant attention slices** + per-MoE-layer `router_logits` + (GPT-OSS) sink mass + projected `A(t)`/null spans → `captures/pair_*.npz`.

**E3 — Expert-conditioned concept attention (the expert-denominator core; soft/head-summed)** (which experts have `Lift>1`, in which layers) → `expert_attention.csv` + `global_share.csv` + `projection_report.json` (projection consistency, §3.3); **the consistency invariant is checked every run** (residual ~1e-15 on real projections).

**E4 — Controls (validation):** random source span `c[t]`, positional (diagonal) baseline, **expert-label permutation test**, **count–Lift Spearman guard**, and **cluster-bootstrap-by-pair per-(layer,expert) Lift CIs + two-sided p-values + BH-FDR** → `controls.json` + `per_cell_significance.csv`.

**E5 — omission vs direct-1:1 contrast (the main conclusion)** (do `Lift_direct` and `Lift_omission` separate; do high-binding experts have low Lift for omitted concepts) → the as-built test is **rank + cluster bootstrap** (the §7 alternative to mixed-effects): Spearman ρ between per-cell `Lift_direct` and `Lift_omission` (predicted < 0) + the binding experts' mean `Lift_omission` with a cluster-bootstrap CI (predicted below 1) → `omission_vs_direct.json` + figures.

**E6 — Non-attention baseline (validation):** the as-built baseline is a **torch-free, non-attention control** — predict the class from a source word's **corpus frequency** (`-log freq`; rarer→direct), AUC ≈ 0.69 on the real corpus, which the E8 attention AUC must beat (showing the signal is not shallow lexical frequency) → `baseline_e6.json`. *The originally-planned static source/target word-embedding-similarity variant needs the model embeddings and is an optional torch extension.*

**E7 — Cross-model generalization (universalization; dimensionless only):** `Lift` distribution, fraction of significantly-high-Lift experts, entropy/concentration of concept attention across experts, analysable-layer fraction; **contrast with 2510.04694's "shared in middle, language-specific in early/late layers"** (we measure attention, they measure routing) → `cross_model_summary.csv` + figures.

**E8 — Downstream omission detection (application):** use E3/E5 metrics as features; a lightweight classifier predicts whether a source content word is omission or direct **from expert-conditioned attention alone**, without reading the output; report AUC + ablations → `downstream_detection.csv` + a model card.

**E9 — Causal input perturbation (formally included):** locate the source concept via gold alignment, apply an "omission-toggling" controlled perturbation (delete/replace the source concept word, or complete an omitted word into something directly translatable), re-capture, and see whether the ECCA signature (especially `Lift_direct`/`Lift_omission`) shifts — giving **causal evidence beyond association**. **Works on all models (input-only, no router hacking, none of the knockout reliability problem),** needing only extra forwards on a small subset (~300 pairs/model). Deliverable `tables/<model>/perturbation.json` (`n_cases`, `mean_binding_drop`, `median_binding_drop`, `frac_dropped`).
> **Decision rule (frozen 2026-07-05, prior to any E9 run):** primary criterion — the pair-cluster bootstrap 95% CI of `median_binding_drop` lies **above 0** (equivalently, the `frac_dropped` CI lies above 0.5), n=400 resamples, per model; companion — a sign test (valid here: the design yields **one case per pair**); measured quantity — the **same peak-incoming-binding feature as E8**; exclusions — cases whose perturbation construction or capture fails are dropped **and counted**; verdicts are **per-model**, with "4/4 direction" as the headline; CIs are two-sided with a directional conclusion.
> *(Implementation note, non-normative — the frozen rule above is unchanged.)* The as-built `perturbation.json` carries the verdict inputs directly: `median_ci_lo/hi`, `frac_ci_lo/hi`, `sign_test_p` (ties excluded, reported as `n_ties`), `supported` (= median-CI lower bound > 0), `n_boot`, `seed`, and the exclusion counters `n_requested / n_planned / n_capture_failed / n_word_untracked`.

---

## 6. Compute / cost optimization (for RTX PRO 6000 96 GB / 120 GB / Xeon 8470Q)

**Master principle: compute the expensive part once (Phase 1 capture); run everything else torch-free from cache on the CPU, using no GPU.** The study is already cheap (it is 1,500 short forwards, not training).

**1. Precision policy (the biggest saving)**
- **GPT-OSS → native MXFP4** (~13–16 GB, cheapest); **the other four → bf16**.
- **No BnB 4-bit:** the new experts are 3D `nn.Parameter`s and bnb only replaces `nn.Linear`, so **4-bit likely will not shrink these models** and adds dequant overhead that slows the forward. bf16 is faster and simpler for models that fit.
- **Mixtral runnability ladder ("make it run," decision 3):** ① **bf16** (93/96 GB, short seq + no_grad + concept-slice-only storage, try first); on OOM → ② **BnB 4-bit nf4** (down to ~28 GB if it quantizes the experts; still ~93 GB if the 3D experts aren't quantized); still OOM → ③ **`device_map="auto"` + `max_memory` placing ~85 GB on GPU and offloading overflow layers to the 120 GB CPU RAM** (accelerate handles it; the forward is slower but fine for 1,500 short forwards); ④ further reduce **sequence length (96/64) / N**. This ladder guarantees Mixtral runs rather than being dropped.

**2. Memory/compute reduction**
- **Cap sequence length at ≤128 tokens** (gold sentences are short; attention is O(L²) — the key saving).
- **Store only concept-relevant attention slices** + router_logits + sink, not full attention tensors (saves VRAM + disk).
- **Adaptive N (§3.5):** N≈1,500 balanced if omission is plentiful, else set by the obtainable omission count; both far smaller than the full 40,715.

**3. GPU-session orchestration (saves rental time)**
- **In one GPU session, load cheapest-to-heaviest:** GPT-OSS → Gemma → Qwen3 → Phi → Mixtral; each "load → capture → unload → next," minimizing idle.
- **Validate the whole pipeline on the cheapest GPT-OSS first** (including the consistency invariant and the cache format), then the heavy models.

**4. CPU / RAM utilization (direct money savings)**
- **E3–E8 are all torch-free** → run on the Xeon 8470Q + 120 GB RAM with **no GPU at all**. Metrics can be iterated at zero GPU cost.
- The 1,500-pair cache (concept slices only) is far smaller than RAM and can be loaded whole.

**5. Download and disk (the main one-off cost)**
- **Download each model once** to a persistent data disk via ModelScope (with `ignore_file_pattern` skipping metal/original/gguf, ~26 GB/model saved).
- ~300 GB disk for all five. If disk is short, **stream-and-delete**: download → capture → delete → next (peak only one model ~93 GB), at the cost of re-downloading on re-runs.

**6. Estimate (orders of magnitude, not a benchmark)**
- Phase 1 capture: GPT-OSS ~3–5 min, Gemma/Qwen3 ~5–8 min each, Phi ~8 min, Mixtral ~13 min → **~40–60 min of GPU compute** (plus per-model load).
- **E9 causal perturbation (included):** ~300 pairs ×5 models ~15–25 min (with perturbed re-capture). If Mixtral uses the CPU-offload rung, its single-model time may rise to ~30–60 min (still one-off).
- **Total GPU time ~1–2 hours**; at standard cloud RTX PRO 6000 hourly rates, **compute cost is negligible**. The main cost is model download and disk storage.
- Conclusion: on this single GPU, compute/cost is **very low and controlled**, with the only GPU expense concentrated in a one-off capture.

---

## 7. Statistical analysis plan (two-class version)

- **Power:** stratified sampling makes per-(layer,expert) counts ≥ tens; `--min-expert-count` filters low-power cells; interpret only well-sampled experts.
- **Uncertainty:** **cluster bootstrap by sentence pair**; report CIs throughout.
- **Controls/artefacts:** random-span + positional controls + expert-label permutation test (null distribution of Lift) + **count–Lift Spearman** guard.
- **Multiple comparisons:** **Benjamini-Hochberg FDR** across (layer,expert) cells.
- **Main contrast (E5):** mixed-effects (random intercepts for pair/expert) comparing `Lift_direct` vs `Lift_omission`; or rank tests + cluster bootstrap.
- **Cross-model:** dimensionless relative quantities only (§5 E7); different tokenizers → concept spans located per model via offsets, compared only at the aggregate level.
- **Pre-registration:** pre-register the main hypotheses (the Lift>1 direction in E3, `Lift_direct > Lift_omission` in E5) and the recipe to avoid p-hacking.

---

## 8. Code (as built)

The pipeline is implemented as the `moe_attn/` package — **19 modules, 4,048 LOC, 163 torch-free self-tests passing**. Every module carries a `USED BY: Ex` docstring tag and inline `# Ex:` markers. Torch is imported by **`model_io` only**; E0/E3–E8 run on CPU from the cache.

**Data / E0:** `align_io.py` (parse gold `j:i/c` 1-based, sure/possible, no posteriors; v1/v2 auto-detect via `resolve_corpus`/`load_v1`/`load_v2`; encoding-tolerant; `AlignedPair`) · `taxonomy.py` (two classes from sure links + corpus audit, strict/relaxed) · `sampler.py` (adaptive 750+750 / `2·n_om` balanced) · `data.py` (load + audit→relax + select; `StudySet`).

**Prompt / projection / E2:** `indexing.py` (bilingual teacher-forced prompt; tokenise once with `offset_mapping`) · `align_project.py` (word→subword projection, build `A(t)`, mark omission source spans, projection-consistency counts) · `model_io.py` (load + `_find_router` for custom routers + eager attn/experts MoE-only + sink detection + **Mixtral OOM ladder** + E1 probe + `capture_pair` = one forward, head-summed target→source, sink-aware `s[t]`, soft routing) · `cache_io.py` (per-pair `.npz`).

**Metric / E3:** `metrics.py` (`ConceptShare`/`Lift`, target-side `c[t]=Σ_{A(t)}attn`, source-anchored by-class view, soft+hard, the consistency invariant).

**Statistics / E4–E8 (all torch-free in `analysis.py`):** `random_span_control`, `positional_control`, `permutation_max_lift`, `count_lift_spearman`, `cluster_bootstrap_lift` (per-cell CIs + p-values), `bh_fdr` (E4); `direct_vs_omission_contrast` (E5 §2.4); `surface_baseline_auc` (E6); `downstream_omission_auc` (E8); `projection_report` (§3.3); **statistical closure (D6/D7/D10):** `word_attention_features`+`frequency_features`+`delta_auc_cluster_bootstrap` (paired ΔAUC vs the frequency baseline on the SAME words, pair-cluster-bootstrap CI), `binding_threshold_sensitivity` (E5 at quantiles 50/75/90), `pair_split_operating_points` (held-out omission precision/recall with pair-cluster-bootstrap CIs; threshold fixed across resamples), `attach_src_word_ids` (verified legacy-capture id reconstruction). `crossmodel.py` (E7 dimensionless summary + `load_layer_significance`) · `perturb.py` (E9 direct→omission toggling) · `plots.py` (lift hist, count-vs-lift guard, `plot_layer_profile_normalized` — D9 normalized-depth layer profile).

**Orchestration / config:** `run.py` (stages E0–E9, CLI `--dataset-version/--dataset-split/--omission-mode/--target-n/--n-boot/--probe-only/--analyze-only/--perturbation/--perturbation-only` (E9 standalone, no re-capture)/`--crossmodel-only` (E7 standalone rebuild)/`--recapture` (force E2 overwrite; capture skips cached pairs by default)/`--sensitivity` (D7 binding-threshold sweep)) · `config.py` (one dataclass: alignment paths, dataset version/split, sampling, two-class, `seq_len_cap=128`, precision policy, `n_boot`, OOM-ladder flags) · `presets.py` (the five models) · `sources.py` (ModelScope download with `ignore_file_pattern`) · `capability.py`, `common.py`.

**Tests:** `tests/selftest.py` — 118 checks covering the gold-format parser, v1/v2 loaders, word→subword projection, two-class labelling, omission null-alignment, the alignment-grounded `c[t]`/ConceptShare, the source-anchored view, the consistency invariant, BH-FDR, the E4 random/positional controls + cluster-bootstrap CIs, the E5 per-expert contrast direction, and the projection report — all built from synthetic alignment + synthetic attention (no torch, no GPU).

---

## 9. Validity, limitations, and honesty

- **Domain:** the TsinghuaAligner gold corpus is **UN/HK formal register**; conclusions are scoped to this domain (no metaphor extrapolation, since that data is no longer used).
- **Omission class size:** content-word omission may be uncommon in formal text → E0 audits first, handled per §3.2; class imbalance handled with weighting/stratification.
- **Subword-projection noise:** word↔subword many-to-many, Chinese segmentation ≠ tokenizer → align Chinese at the character level then aggregate; report projection consistency.
- **Asymmetry of the source-anchored omission view:** direct is dominated by the counterpart while omission is residual attention; both use the same `a[t,j]`/`s[t]` but different aggregation — stated in §2.3, do not overstate symmetry.
- **Causation (included):** E3–E6/E8 are associational + predictive; **causation is carried by E9 input perturbation** (all-model, input-only, no knockout reliability problem). Expert knockout (former E7) was removed because editing logits is a no-op on custom routers (Mixtral/Qwen3).
- **Omission class size is the main uncertainty:** count strictly first, then adapt per §3.5 (relax definition / set N by omission count); if still sparse, the omission conclusions rest on the 8/16-expert models, with the 128-expert models supporting only the direct-side and aggregate claims.
- **Memory/quantization:** Mixtral bf16 is tight (93/96); GPT-OSS MXFP4+eager needs on-device confirmation. Validate first with `--probe-only` + small N.
- **Boundary with 2510.04694:** same models, so related work must state "we do attention+alignment, not routing distributions," and use their layer profile for cross-validation, not repetition.

---

## 10. Deliverables and paper framing

- **Selling point:** in sparse MoE LLMs, anchoring cross-lingual concepts with gold word alignment, demonstrate (or falsify) that "there exist experts specialized for faithful 1:1 correspondence," and that **omission = the absence of this binding at the expert level**, predictable from internal attention alone — filling the attention × alignment × expert gap between 2510.04694 (routing) and the NMT alignment line (dense).
- **Figures:** per-model Lift histograms + count-vs-Lift guard plots; `Lift_direct` vs `Lift_omission` boxplots/scatter; dimensionless cross-model bars + a contrast against 2510.04694's layer profile; an omission-detection ROC.
- **Structure:** methods (ECCA + expert denominator + alignment-derived two classes) → E3 observation → E4/E5/E6 validation → E9 causation (input perturbation) → E7 universalization → E8 application.

---

## 11. Confirmed decisions and the remaining (E0-driven) items

**Locked design decisions (pre-capture):**
1. **Omission definition:** **strict first (no sure link)**; **relax (include possible-only)** only if the E0 audit finds too few.
2. **Causal experiment:** **include E9 input perturbation** (all-model, no knockout reliability problem).
3. **Mixtral:** do not drop on OOM; follow the §6 ladder "bf16 → 4-bit → CPU offload → shorter seq / smaller N" to **make it run**.
4. **N:** **adaptive** — N≈1,500 balanced if omission is plentiful; otherwise set by the obtainable omission count (`N=2·n_om`), still balanced (§3.5).

**Items resolved automatically by the E0 corpus audit:**
- whether omission must be relaxed to include possible (depends on the strict count);
- the final N and class mix (depends on the obtainable omission count);
- which rung of the ladder Mixtral lands on (depends on whether it OOMs).

The code is fully implemented per §8. On-device run order: get GPT-OSS (cheapest) end-to-end with the consistency invariant first, then Gemma/Qwen3/Phi, finally Mixtral (with the runnability ladder). The E0 omission-count audit is step one and automatically settles the three remaining items above.

---

## 12. Implementation status (as built) & real-data audit

> **E9 status:** decision rule **pre-frozen 2026-07-05** (see the boxed rule in §5, written before any E9 run); the E9 forwards themselves have **not yet been executed**.

**Built and verified (torch-free, against the real corpus):**

- **Reader** — `align_io` parses the real gold `.wa`/`alignment` format `j:i/c` (1-based; `c=1` sure, `c=0` possible; one-to-many supported; gold has no real-valued posteriors). It auto-detects the **v1** (`devset`+`tstset`, 900) and **v2** (`chinese`/`english`/`alignment`, 40,715) layouts and is encoding-tolerant (v2/english carries one stray non-UTF-8 byte → `errors="replace"`). Verified loads: v2 = **40,713** usable pairs (2 blank src/tgt skipped), v1 = **900** == the first 900 of v2.
- **E0 audit on the full v2 (ground truth):** strict omission = **128,697 words / 29,819 pairs**; direct (mutual 1:1) = **318,814 words / 40,149 pairs**; relaxed omission = 329,862 words. The "omission rare in formal register" worry is **refuted** — strict omission is abundant, so sampling resolves to **N=1,500 balanced (750+750), STRICT, no relaxation** (1,492 pairs selected after dedup; 12,419 direct + 5,706 omission tracked words). E6 non-attention baseline AUC = **0.689** on this set.
- **Metric core** — `c[t]=Σ_{j∈A(t)}attn[t,j]` (head-summed), sink-aware `s[t]` (real-position row-sum), `ConceptShare`/`Lift` (soft primary + hard), the **consistency invariant** (residual ~1e-15 on real projections).
- **Statistics (§4/§7)** — random-span control (aligned/random ≈ 15× on planted bindings), positional/diagonal control, expert-label permutation null, count–Lift guard, **cluster-bootstrap-by-pair** per-cell Lift CIs + two-sided p-values + **BH-FDR**, and the **E5 per-expert contrast** (planted check: Spearman(`Lift_direct`,`Lift_omission`) = −0.92, binding-expert `Lift_omission` CI = [0.38, 0.41], hypothesis supported).
- **OOM ladder (§6, decision 3)** — implemented: native MXFP4 skips the ladder; otherwise bf16 → 4-bit → accelerate CPU offload (caps GPU via `max_memory`, overflow to the 120 GB RAM); the final rung instructs reducing `--seq-len-cap`/`--target-n`. The rung used is recorded on the model.
- **Tests** — 118 torch-free self-tests pass; the whole E0/E3–E8 path runs end-to-end on real-data projections.

**Stages requiring an on-device GPU run (outside torch-free CPU unit tests):** E1 probe / E2 capture / E9 perturbation; MXFP4 + eager coexistence on Blackwell; the Mixtral bf16 fit (93/96 GB) and which ladder rung it lands on. Recommended first step: `python run.py --model gptoss --align-dir <TsinghuaAlignmentEvalSet> --probe-only --limit 50` to confirm analysable layers > 0, then capture cheapest→heaviest.

**Documented deviations (honest):** E6 is implemented as a torch-free corpus-frequency baseline serving the same control role as the planned static-embedding baseline (the embedding-similarity variant is an optional torch extension); E5 uses the §7 rank-+-cluster-bootstrap path rather than a full mixed-effects fit (equivalent for the directional hypothesis, and dependency-free).
