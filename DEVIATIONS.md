# Deviations from PREREGISTRATION.md

Each entry: date, what changed, why, and which analyses it affects. Entries are
appended before the affected analysis is run. The pre-registration itself is
never edited.

## 2026-11-30 — Gate 1 threshold clarification: transfer must be above zero

**What.** The Gate 1 criterion "test transfer is at least 10× the best control" is evaluated as
`transfer > 0 and transfer >= 10 * best_control`. The pre-registered wording is kept; the added clause only
rules out the degenerate case where transfer and every control are exactly zero, which the literal inequality
`0 >= 10 * 0` would pass.

**Why.** Found in an end-to-end smoke test on a random tiny model (all accuracies zero), where the literal
inequality reported the criterion as satisfied. No real data existed when this was recorded.

**Affects.** Gate 1 (H0) only. No other threshold changes.

## 2026-11-30 — Added exploratory analysis: span-restricted Procrustes

**What.** Alongside the primary, pre-registered Procrustes map (full rotation R = U Vᵀ from the SVD of
Z_Bᵀ Z_A, one global scale), step 4 also reports a span-restricted variant at the selected layer pair:
singular directions whose singular value is below numpy's default rank tolerance
(σ_max · max(d_A, d_B) · ε_float64; the tolerance and the retained rank are saved with the run) are dropped,
so R_r = U_r V_rᵀ, and the mapped key is μ_B + s · R_r (z_A − μ_A). Components of a test key outside the
training span therefore map to the recipient's training mean. The scale s is the same as in the primary map.

**Why.** When n_train < min(d_A, d_B) the full rotation is not unique on the orthogonal complement of the
training span (the SVD returns an arbitrary completion). Milestone 1 pairs are expected to be in this regime
(about 1,000–2,500 shared training facts against widths of 1,536–3,072). The variant measures how much of the
primary result depends on that arbitrary completion.

**Affects.** Nothing pre-registered. The primary result, layer selection and Gate 1 use the full rotation.
The variant is labelled exploratory and reported next to the primary number for every pair.

## 2026-12-01 — Relation filter: at least 20 *effective* answers (replaces "at least 20 distinct answers")

**What.** A relation is primary only if it has at least 20 effective answers, 1 / Σ_o p_o², where p_o is the
share of the relation's records whose answer is o. It is computed on the full relation before any recall
filtering: for LRE on every sample in the relation file (duplicate subjects included), for CounterFact on every
record of that relation. When answers are evenly spread this equals the distinct count, so the rule then
agrees with the old one.

Under this rule six LRE relations leave the primary set (effective answers in brackets):
`person_native_language` (2.30; 63.9% of samples are "French"), `person_occupation` (4.89),
`product_by_company` (8.16), `star_constellation` (15.10), `country_currency` (15.52) and
`city_in_country` (16.20). Their facts stay in the facts file with `primary = False`, so they can be reported
as exploratory. They never enter layer selection, Gate 1 or any pre-registered analysis. Relations already
excluded under the distinct-answer rule are also below 20 effective answers, so they stay out.
`PairData` (step 04 and later) now loads primary facts only, unless it is explicitly told otherwise.

**Why.** The rule exists because a wrong guess hits the donor's answer too often. A distinct count misses skew:
`person_native_language` has 30 distinct answers, but a guess drawn from its answer distribution matches the
donor's answer 43% of the time (Σ p_o² = 0.43).

**When.** Decided after the step-02 recall counts of 2026-12-01 (run `results/m1_recall/`, which is kept as
the record of where we started) and before any key, map, transfer or similarity result existed.

**Affects.** The fact set for every analysis (Milestone 1 onward). No threshold, metric or outcome measure
changes.

## 2026-12-01 — Data: add CounterFact (fallback named in CLAUDE.md)

**What.** Every Milestone 1 pair had fewer than 1,500 shared facts (842 to 1,177; `results/m1_recall/pair_counts.md`),
so CounterFact (Meng et al., 2022) facts are added, as CLAUDE.md prescribes.

- Source: the original ROME release, https://rome.baulab.info/data/dsets/counterfact.json, downloaded 2026-12-01,
  21,919 records, sha256 `d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f` (checked by step 01).
- Each record's `requested_rewrite.prompt` is the template (with `{}` for the subject), and
  `requested_rewrite.target_true.str` is the answer. Templates vary between records of the same relation. The
  recipient pairing stays "same relation, same split, different answer", so donor and recipient prompts may
  use different templates of the same relation.
- Relation rules are the same as for LRE: at least 20 effective answers (computed on all CounterFact records of
  the relation), answers stable over time, and no numeric answers (CounterFact has none).
  - Kept (effective answers): P138 named after (112.0), P276 location (87.8), P131 located in the
    administrative territorial entity (79.0), P19 place of birth (66.1), P36 capital (46.1), P740 location of
    formation (44.4), P159 headquarters location (39.9), P17 country (28.4), P27 country of citizenship (28.1),
    P20 place of death (24.1).
  - Dropped as unstable over time, despite at least 20 effective answers: P127 owned by (27.0). Also dropped:
    P190 twin city (52.2). Twinnings are created and suspended over time, and the relation is one-to-many:
    115 of its 233 subjects carry several different true answers (e.g. Moscow: Amsterdam, Cairo, Beirut,
    Berlin, …), so "the donor's answer" is not well defined.
  - Dropped for fewer than 20 effective answers: every other CounterFact relation (P176 17.7 and below),
    including employer P108, position held P39, record label P264 and member of P463, which would also fail
    the stability rule.
- Duplicates. A CounterFact fact is dropped if its (subject, answer) pair, casefolded and stripped, equals any
  LRE fact in the facts file. This removes most of P159 and P17, because LRE's `company_hq` and
  `landmark_in_country` were built from those CounterFact relations. Within a CounterFact relation, a
  repeated subject keeps its first record by `case_id`, the same rule as for LRE samples.
- The recall filter, matching rule, splits by subject across both sources (one global assignment, seed 0;
  this re-draws the LRE splits) and the 5,000 training-fact cap are unchanged.
- New outputs go to `results/m1_facts_v2/` and `results/m1_recall_v2/`. The LRE-only runs in
  `results/m1_facts/` and `results/m1_recall/` are kept unchanged as the record.

**Why.** CLAUDE.md names CounterFact as the fallback when a pair has fewer than about 1,500 shared facts.

**When.** Decided after the step-02 LRE recall counts and before any key, map, transfer or similarity result.

**Affects.** The fact set for every analysis. Each pair's test-set chance hit rate (Σ p_o² over its test
answers) is reported next to the controls.

## 2026-12-03 — Implementation choices for P1–P5 not fixed by Registration 2 (before any Milestone 2 data)

**What.** Registration 2 (https://osf.io/vw5d4) defines P1–P5 and their thresholds but leaves the following
implementation details open. They were fixed while writing the code and rehearsing it on Milestone 1 pairs
(exploratory), before recall, keys, maps or any other computation on a Milestone 2 model. For review by the human
before the Milestone 2 runs.

- **Answer probe (P2, P3).** One ridge probe per model and layer, pooled over relations (both registrations:
  "for each model, a ridge probe maps keys at each layer"; CLAUDE.md had said "per relation" and is corrected).
  Fitted on all the model's recalled primary training facts (capped as in step 04), not only a pair's facts;
  splits are global, so there is no leakage. Dual form on centered keys and targets, λ = α · tr(X_c X_cᵀ) / n with
  α ∈ {1e-4, 1e-3, 1e-2, 1e-1, 1, 10}, chosen on the model's validation facts pooled over relations (ties: smallest
  α). Target: the output-embedding row of the first token of " " + object. Score: the candidate with the highest
  cosine similarity to the prediction; candidates are the distinct first-token ids of all primary facts of the
  relation, so answers that share a first token are one candidate.
- **RPA (P2).** On all of the pair's validation facts. The RPA-selected cell is the argmax with ties to the lowest
  layers, as for validation selection; when it equals the validation-selected cell, step 04's test outcomes are
  reused (identical computation).
- **Probe basis (P3)** = top-k right singular vectors of the pooled probe's weight matrix at ℓB. **PCA basis** and
  the mean μ_B = the recipient's training keys of the pair at ℓB (the keys the map is fitted on).
- **P1.** Similarity on all of the pair's validation facts. z-score statistics and principal components from the
  pair's training keys of that model and layer. PC removal acts on centered keys (training mean); a "centered"
  version (m = 0) is reported as its reference. Procrustes similarity (Williams et al. 2021) is descriptive.
  Peak distance = Euclidean distance between peak centroids in (donor depth, recipient depth). "Shrinks the median
  distance" and "raises the median ρ" are evaluated as differences of medians across included pairs.
- **Peaks (P1, P5).** A surface whose maximum is not positive has no peak (NaN). P5's bootstrap resamples
  validation facts jointly across cells; replicates with an undefined peak are excluded and counted.
- **P4.** Rescaled ridge with λ = α · ‖Z_A‖_F² / n_train, α ∈ {1e-3, 1e-2, 1e-1, 1, 10}, chosen on validation
  transfer at the selected cell (ties: smallest α), then scored on test.
- **Thresholds** are inclusive ("at least"). An undefined Spearman ρ (constant surface) fails any criterion it
  enters and is counted, not dropped.

**Affects.** How P1–P5 are computed in Milestone 2. No threshold, model, data or decision rule changes.

**Approval (2026-12-03).** The human reviewed this entry after Block D (notes/m2_prep.md) and approved it as
written, before any Milestone 2 computation.

## 2026-12-03 — Procrustes completion off the training span (corrects a sentence of Registration 2; before any Milestone 2 computation)

**What Registration 2 got wrong.** Section 4 of Registration 2 says the Procrustes SVD "may be computed in the
space spanned by the training facts or on the GPU" and that the gesvd fallback may be used, and then: "Neither
changes any estimate." That sentence is wrong for one part of the map. When n_train < min(d_A, d_B) the orthogonal
Procrustes solution is not unique off the span of the training keys: Z_Bᵀ Z_A has rank at most n_train − 1, and
any isometry between the two orthogonal complements gives the same Procrustes objective. Every implementation
fills that part arbitrarily, including Milestone 1's numpy path (LAPACK gesdd), so two correct implementations
give different maps there and different transfer outcomes. Evidence: notes/m2_prep.md, Section 2
(`results/m1_exploratory/procrustes_check/`, `results/m1_exploratory/procrustes_completion_spread/`): numpy
versus the fast path flips a mean 3.2% (max 5.6%) of per-fact outcomes against a batch-size noise floor of mean
0.7%, the same size as the flips between seeded random completions (3.6%). On the training span the two paths
agree (mapped training keys to about 4e-13).

**What Milestone 2 does (the human's decision, option 1 of notes/m2_prep.md).**

- *Primary map.* The fast path (SVD in the span of the training facts, torch float64) with one explicit,
  reproducible completion used for every cell of every pair and for every Procrustes map of steps 04 and 06–11
  (sweep, test, noise floor, shuffled-correspondence control, RPA, restricted swaps, rotation accuracy in P4):
  completion seed 0, on the same device (the GPU, `cuda`) and the same code path (`pkt.maps`,
  `fit_procrustes_factored`) throughout. The completion is R_off = Q_B⊥ G Q_A⊥ᵀ, where Q_A⊥ and Q_B⊥ are the
  bases of the complements of the training spans from the complete QR of each model's centered training keys, and
  G is a Haar-random semi-orthogonal (d_B − n) × (d_A − n) matrix drawn with numpy's `default_rng(seed)`
  (`pkt.maps.random_semi_orthogonal`). The seed, the device and the code path are recorded in each run's
  `meta.json`. The complement bases come from the QR routine of the device, so the completion is reproducible on
  the same device and library versions (recorded), not across devices.
- *Completion band.* At each pair's selected cell, step 04 also reports test transfer under 5 further seeded
  completions (seeds 1–5): each value and their minimum and maximum, next to the primary number.
- *Span-restricted map* (entry of 2026-11-30; no completion, so it is identified) is reported next to both, as
  Registration 2 already lists.
- Neither the band nor the span-restricted map enters layer selection, the per-pair criteria, Gate 1b, the
  included-pairs rule or any of P1–P5. All of those use the primary map.
- When n_train ≥ min(d_A, d_B) the rotation is unique; there is then no completion, the seed is unused, and the
  band is reported as not applicable.

**Milestone 1.** Its numbers stay as computed with the numpy path (`procrustes_method: reference` in
`configs/m1_sweep.yaml`). They are reproducible with the same LAPACK build only; this is stated wherever they are
reported.

**Why.** The registered estimator ("orthogonal Procrustes with one global scale") does not determine the map off
the training span, and the alternatives were worse: the numpy path is about 10× slower and its completion is just
as arbitrary but not explicit; making the span-restricted map primary would be a larger departure from the
registered estimator.

**When.** Decided by the human on 2026-12-03, after Block D (Milestone 1 pairs only, exploratory) and before
recall, keys, maps or any other computation on a Milestone 2 model.

**Affects.** How the registered Procrustes map is completed off the training span in every Milestone 2 analysis.
No threshold, model, data, grid or decision rule changes.

## 2026-12-06 — Milestone 3: DeepSeek-LLM-7B-base adds no start token (Registration 3's expectation was wrong; no change to the plan)

**What was found.** Registration 3 (H5) says each model's start-token status "is read from its tokenizer's output on
the prompts before any recall run", and that the configuration files led us to expect a start token for
DeepSeek-LLM-7B-base and Llama-3.1-8B and none for Qwen3-8B-Base and OLMo-2-1124-7B. Read from the tokenizers' output
on all 11,684 prompts (`results/m3_start_tokens/`, before any model was loaded): Llama-3.1-8B adds
`<|begin_of_text|>`; OLMo-2, Qwen3 **and DeepSeek** add nothing. DeepSeek's `tokenizer_config.json` says
`add_bos_token: true` with `tokenizer_class: LlamaTokenizerFast`, but its `tokenizer.json` has no template
post-processor, and transformers 5.24.1 (the version of every Milestone 2 run, which Registration 3 fixes) loads it
as a plain `TokenizersBackend` that ignores the flag (it prints a warning about the class mismatch).

**What Milestone 3 does.** Nothing changes. DeepSeek is run with the tokenizer output as loaded by
`pkt.models.load_tokenizer`, the loader of every earlier run ("keep each tokenizer's default special tokens"), so its
prompts carry no start token, and its start-token status for H5 is "none", as the registered rule (tokenizer output)
gives it. Forcing a start token would change the prompts and the loader for one model, and would be a choice made
after seeing which parts of H5 it makes testable; that is the less conservative option and is not taken.

**Consequences.**
- Three of the four models have no start token; whether each is "affected" is decided by the registered count
  (at least 5 position-0 facts among its training facts), after recall.
- Only Llama-3.1-8B adds a start token, so no pair joins two start-token models and **H5 (c) is untestable**, as
  Registration 3 provides for.
- DeepSeek-LLM-7B-base is evaluated without the start token its configuration intends. Its recall and transfer may
  be lower than with one. A run with a forced start token would be exploratory and is not part of this block.

**When.** Recorded after the tokenizer-only check of step 2 and before any Milestone 3 model was loaded.

**Affects.** H5 (which models are affected; part (c) untestable). No data, prompt, map, grid, threshold or decision
rule changes.

## 2026-12-06 — Milestone 3: DeepSeek-LLM-7B-base cannot decode 13 accented letters (no change to the plan)

**What was found.** The tokenizer file of deepseek-ai/deepseek-llm-7b-base stores 13 accented letters
(ø ö ú ÿ õ ÷ û ý À ù Á þ ü) as added tokens, and its own ByteLevel decoder turns each of them into U+FFFD when ids
are decoded (the same with the `tokenizers` library alone, so it is the model's file, not the loader). Encoding and
character offsets are correct, so prompts and last-subject-token positions are unaffected. Found by the position
tests, before any model was loaded.

**Effect.** The recall filter and the transfer criterion match the decoded continuation against the answer. For
DeepSeek, an answer that contains one of these letters can never match: 24 of the 9,032 primary facts (21 train,
3 validation, 0 test; nearly all in `person_father`), 25 of all 11,684. These facts cannot count as recalled by
DeepSeek, so they drop out of its six pairs through the registered recall filter. No fact can be wrongly counted as
recalled or transferred.

**What Milestone 3 does.** Nothing changes: the same decoding and matching for every model, as registered. Repairing
the decoder for one model would change the recall filter for that model only.

**Tests.** `tests/test_positions.py` checks positions by decoding the ids; where the decoded text holds U+FFFD that
the prompt does not, it now rebuilds the text from the character offsets (the quantity the positions come from).
The assertions are unchanged.

**When.** Before any Milestone 3 model was loaded. **Affects.** DeepSeek's recalled facts (at most 24 primary facts
fewer). No threshold or decision rule.

## 2026-12-06 — Milestone 3: implementation choices not fixed by Registration 3 (before recall, keys or any sweep)

**What.** Registration 3 (https://osf.io/d37us) fixes the hypotheses, maps, template and thresholds and leaves the
details below open. Each takes the stricter or the least-changed reading, and was fixed before any recall, key or
transfer was computed on a Milestone 3 model. None changes data, prompts, matching, splits, grid, maps, template,
thresholds or decision rules.

- **Sweep (`scripts/m3_sweep.py`).** Every validation cell, test run and control is a standard run with batch 64
  (step 04's protocol). Block G's stacked batches are not used. In a cell where map A drops no training fact, A and
  F are the same map, so the cell is run once and its outcomes stored for both.
- **Shuffled-correspondence control "with map A's means and scale".** The training facts map A keeps at its selected
  cell are the fitting set; their donor rows are permuted (numpy `default_rng(0).permutation`) and the
  span-restricted rotation is fitted on the broken correspondences. Means and scale are then exactly map A's.
  (Block G re-applied the exclusion rule after permuting all rows, which moves the means and scale slightly when a
  fact is dropped; with no fact dropped the two are the same computation.)
- **Random-map control:** `random_rotation_map(map A, seeds 0–4)`; **recipient mean:** map A's μ_B; **self-swap
  reference:** test accuracy at the recipient layer with the best validation self-swap (as in Milestone 2);
  **chance rate:** `pkt.evaluate.same_relation_chance_rate` (without replacement, weighted by test facts);
  **seeded-completion map:** Registration 2's primary map (all training facts, completion seed 0, GPU) at map A's
  selected cell; **noise floor:** map A's test run repeated at batch size 1.
- **Included pairs:** per-pair criteria under map A and at least 200 shared test facts (as in Milestone 2).
- **H1.** Peak and Δ from map A's validation outcomes with `pkt.surfaces.p5_delta` (Milestone 2's P5 code).
- **H2.** ρ_T: T on the pair's grid against map A's validation surface. Similarity on all of the pair's validation
  facts; z-score statistics from the pair's training keys of that model and layer (as in Registration 2's P1). An
  undefined ρ fails the criterion it enters and is counted. Thresholds are inclusive.
- **H3.** Test transfer under map A at the template-selected cell is computed inside the sweep script (the cell
  depends only on the frozen T and the grid). "Within 5 percentage points" is an absolute difference of at most
  5.0 points in either direction. The ratio is template-cell transfer over validation-cell transfer.
- **H4.** A direction's peak is its peak-region centroid (H1's). On the plane (X depth, Y depth), X→Y's peak is
  (donor depth, recipient depth) and Y→X's is (recipient depth, donor depth). A similarity score's miss is the mean
  distance from its own peak-region centroid (cells at least 90% of its maximum) to the two transfer peaks.
- **H5.** A model's "training facts" are the primary facts it recalls in the train split. Position 0 is read from
  the key index of step 03 (last subject token at index 0 of the unpadded sequence). (a) is judged on **every**
  position-0 training key (the smallest of their norms against 10× the median norm of all the model's training
  keys at that layer), at more than half of the model's grid layers; the median position-0 norm is reported
  alongside. (b) and (c) run over included pairs (Section 6 of Registration 3 leaves other pairs out of H1–H5);
  the same medians over all 12 pairs are reported alongside. Gains are in percentage points of test transfer, map A
  minus map F, each at its own validation-selected cell.

**Affects.** How Gate 1c and H1–H5 are computed. No threshold changes.
