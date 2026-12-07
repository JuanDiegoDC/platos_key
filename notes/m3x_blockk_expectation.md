Block K expectation. Written on 2026-12-07 by Claude (chat) and committed before any Block K computation.

**Question 1: does a directional geometric score find where transfer works?**

The symmetry floor binds only scores that are the same whichever model is the donor; a directional score is not
bound by it. The standard directional measure is linear predictivity: how well one model's keys at one layer
predict, by ridge regression, the other model's keys at another layer, scored as R² on held-out facts. If the floor
is the main reason similarity misses, linear predictivity from donor to recipient should track transfer. If it does
not, then what predicts transfer is not geometric correspondence, even once direction is taken into account.

Definitions, fixed here:

- LP_{X→Y}(ℓX, ℓY) = 1 − Σ‖y − ŷ‖² / Σ‖y − μ_Y‖², summed over the pair's validation facts, where X is the donor.
  - ŷ is the ridge prediction of Y's key at ℓY from X's key at ℓX.
  - The ridge is fitted on the pair's training facts (the same capped training set as the sweep), in dual form,
    with λ = α · tr(X_c X_cᵀ) / n, where X_c are the centred training keys of the fit set.
  - μ_Y is the mean of Y's training keys in the fit set.
- Primary variant: α = 0.1.
  - Training facts that map A drops at that cell are left out of the fit.
  - Validation facts are left out of the evaluation if their key on either side exceeds 5× the median norm that map
    A's rule uses at that layer (the pair's training keys of that model). The number left out is reported.
- Secondary variants: α = 0.01 and α = 1 with the same exclusions, and α = 0.1 with no exclusion.
- LP is computed on every cell of each pair's map A grid, for all 24 directed pairs (12 from Milestone 2, 12 from
  Milestone 3).
- ρ_LP is the Spearman ρ across cells between LP_{X→Y} and the pair's map A validation transfer surface.
- The LP peak is the centroid of cells with LP at least 90% of its maximum (undefined if the maximum is not
  positive).
- The miss is the Euclidean distance, on the (X depth, Y depth) plane, from the LP_{X→Y} peak to the X→Y transfer
  peak. It is compared with D/2 of that unordered pair (`paper/data/peaks.csv`).
- Readings:
  - **Direction suffices:** the median ρ_LP over the 24 pairs is at least 0.70, and the miss is below D/2 in at
    least 75% of pairs.
  - **Geometry misses even with direction:** the median ρ_LP is below 0.40, or the miss is at least D/2 in at least
    75% of pairs.
  - **Partial:** anything else.

  The 0.70 and the 75% follow Registration 3's H2.
- Also reported, with no expectation:
  - the LP-selected cell (argmax, ties to the lowest layers);
  - validation transfer there for all 24 pairs, and test transfer there for the 12 Milestone 3 pairs, beside the
    validation-selected and template-selected cells;
  - the reverse-direction surface LP_{Y→X} on the same plane, its peak, and the distance between the two directional
    LP peaks.

My guess, with low confidence: LP peaks near equal relative depth, as the symmetric scores do, which would give the
second reading.

**Question 2: does the donor's late key carry the answer, or only an address into the recipient's memory?**

The Plato's Key post reports that rotated donor keys recover 267 of 1,463 "dark memories" (18%), with no control
above 1.1%. Dark memories are facts that the donor recalls and the recipient misses, but that the recipient stores
by at least one of three checks. The post reads this as the key acting as a query into the recipient's own memory.
It does not report transfer on misses that the recipient does not store, and that is the case tested here. If the
key only addresses the recipient's memory, transfer should fail on facts the recipient does not store. If the key
carries the answer, it should succeed on some of them.

Definitions, fixed here:

- **Donor-only facts** of a directed Milestone 3 pair are the primary facts the donor recalls and the recipient does
  not (saved recall runs).
- **Pairing.** Each donor-only fact is paired, with seed 0, with a recipient prompt from the pair's shared facts of
  the same relation and split that has a different answer. Donor-only facts without such a partner are skipped and
  counted.
- **Stored or not stored.** Each donor-only fact is classified by running three checks on the recipient alone,
  following the post. A fact counts as **stored** if it passes at least one check. All checks use the recall
  filter's matching rule and greedy decoding of up to 8 new tokens, except (c), which uses scores.
  - (a) Three in-context examples. The recipient is correct when its prompt is preceded by three examples.
    - The examples are training-split facts of the same relation that the recipient recalls and whose answer
      differs from the query's answer.
    - They are chosen with a seed derived from 0 and the fact's index.
    - Each is written as its prompt, then " " + its answer, then a newline.
  - (b) Paraphrased prompt. The recipient is correct under a paraphrase:
    - LRE facts use the relation's first `prompt_templates_zs` entry that differs from the template the fact's
      prompt uses;
    - CounterFact facts use the first paraphrase prompt of the CounterFact record the fact came from (the record
      chosen by the facts builder's rule).
    - Facts with neither skip this check and are counted.
  - (c) Ranking. The correct answer has strictly the highest total log-probability among up to 50 distinct answers
    of the same relation.
    - The score is the sum over the tokens of " " + answer after the prompt, by teacher forcing.
    - The candidates are the correct answer plus up to 49 other distinct primary answers of the relation, drawn
      with seed 0, or all of them if there are fewer.
- **Measures at the pair's map A validation-selected cell**, on all of the pair's donor-only facts, validation and
  test. None of them was used to choose the cell, which was selected on shared validation facts.
  - **Transfer:** map A, fitted exactly as in the sweep.
  - **Self-swap:** the recipient's own key for the donor-only subject, at the same layer, inserted into the same
    recipient prompt.
  - **The registered controls:**
    - random semi-orthogonal maps with map A's means and scale (5 seeds);
    - shuffled-correspondence map A;
    - the recipient's training mean;
    - no swap.

    The best control is the largest of these.
- **Per-pair verdict,** judged on the **not-stored** donor-only facts. A pair is evaluable if it has at least 50 of
  them.
  - **Answer carried:** transfer exceeds max(self-swap, best control) by at least 10 points, and the paired 95%
    bootstrap CI of transfer − self-swap lies above zero.
  - **Address only:** transfer exceeds max(self-swap, best control) by less than 5 points.
  - **Mixed:** anything else.

  Stored donor-only facts get the same measures, reported beside them. This is the post's dark-memory comparison,
  with their 18% quoted as context.
- **Readings:**
  - **Answer:** at least 75% of evaluable pairs are "answer carried".
  - **Address:** at least 75% of evaluable pairs are "address only", while in the median pair transfer on stored
    facts is at least 10 points above its own best control.
  - **Mixed:** anything else.
- **Row slice** (validation donor-only facts, reported separately for stored and not-stored facts). Transfer along
  the row of the selected recipient layer, at every donor grid layer, compared with the saved shared-fact validation
  transfer on the same row.
  - Peak donor depth along the row = the centroid of the cells with transfer at least 90% of the row's maximum.
  - Expectation under "answer": the not-stored row peaks at a donor depth at least as late as the shared-fact row.

My guess for Question 2: no confident guess. The post's reading predicts "address".

What was known when this was written:

- The saved recall files give 113–686 pairable donor-only facts per Milestone 3 pair (validation and test together).
  This count was made in the chat container from `results/m3_recall/*/recall.parquet`; it is not a saved run.
- Only 5 of the 12 primary LRE relations have a second `prompt_templates` entry, so check (b) uses
  `prompt_templates_zs`, which every one of them has.
- No LP value, no stored/not-stored check, no donor-only swap and no recipient key for a donor-only fact had been
  computed.
- P2's rotated-probe accuracy, a directional functional score, reached a median ρ of 0.37 with transfer in
  Milestone 2 (saved).
- The post's dark-memory numbers above come from the post, not from this project.
