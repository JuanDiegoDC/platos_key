# Block I report — exploratory (after Milestone 3)

Everything here comes after Registration 3's confirmatory results (tag `m3-confirmatory`, commit 6a9ff2a,
`notes/m3_report.md`) and changes none of them. Every table is exploratory (after Milestone 3).

## Step 1b — analysis and expected direction, written before the computation

Written and committed on 2026-12-06 before `scripts/m3x_cpu.py inflation` was run for the first time.

Analysis. "Flagged" is map A's rule: a training key whose norm is above 5× the median norm of the training keys at
that layer. Frobenius inflation of a set of training keys = centred Frobenius norm of all of them over the centred
Frobenius norm without the flagged ones (1 when nothing is flagged).

1. Per model and grid layer, both milestones (the model's own training facts): number of flagged keys, how many of
   them sit at token position 0, Frobenius inflation.
2. Per directed pair of both milestones where maps A and F were both swept, at map A's selected cell and on the
   pair's own training facts: donor-side inflation (at ℓA) and recipient-side inflation (at ℓB); the validation gain
   (A minus F at that same cell) and the test gain (each map at its own selected cell). Spearman ρ across pairs
   between each gain and each side's inflation; one scatter of gain against recipient-side inflation.
3. H5(b) and H5(c) recomputed with "affected" defined by measurement: a side is affected at a cell if map A's rule
   flags at least one of the pair's training keys there.

Expected direction. The gain of A over F rises with recipient-side inflation; donor-side inflation matters less
(a smaller ρ than the recipient side's).

Status. Exploratory. H5 as registered stays **not supported**. Under the measured definition, (b) is close to
circular (where nothing is flagged at a cell, A and F are the same map there), so (c), the pairs with nothing
flagged on either side, is the informative part.

What was already known when this was written: the Block H report (per-pair gains of Milestone 3, the number of
facts map A drops per pair, position-0 norm ratios per model) and the Block G report (Milestone 2 gains into
Qwen2.5). No inflation value per pair had been computed for Milestone 3, and no ρ for either milestone.

## Step 3 — prediction, written before anything in the step was run

Written and committed on 2026-12-06 before DeepSeek's tokenizer files were opened for the variant and before any
step 3 computation.

Prediction. With its configured start token prepended, DeepSeek has no position-0 subject keys; map A drops no
training fact for position-0 reasons; the gain of A over F is within ±2 points in both directions
(llama-3.1-8b→deepseek-7b and deepseek-7b→llama-3.1-8b; this is Registration 3's H5(c) bound, used here as an
exploratory check); and map F's transfer rises toward map A's.

What was already known when this was written: steps 1, 1b and 2 above (in particular, one of the three keys map A
drops for Llama↔DeepSeek, "Lancaster Newspapers, Inc.", sits at token position 9, not 0, so a start token is not
expected to remove it).
