# Appendix notes (conventions to state in the paper)

Collected while implementing Milestone 1; each item is a convention the paper must state explicitly.

- **Layer index and depth.** Layer ℓ (0-indexed) denotes the output of decoder block ℓ, read and written with
  a forward hook on `model.model.layers[ℓ]`. Depth is defined as depth(ℓ) = (ℓ + 1) / n_layers, the fraction of
  decoder blocks applied at that point; the output of the last block has depth 1. The embedding output (depth 0)
  is not part of the layer grid. All depth ranges in the paper (the 15–50% Gate 1 window, the 70% sweep limit,
  the comparison with the post's 22–38% transfer peak) use this definition.
- **Layer grid.** Every layer for models with at most 28 layers, every second layer otherwise, restricted to
  depth ≤ 0.70. Qwen2.5-1.5B and Llama-3.2-3B (28 layers): ℓ ∈ {0, …, 18}; Granite-3.1-2B (40 layers):
  ℓ ∈ {0, 2, …, 26}.
- **Key.** The hidden state at the last token whose character span overlaps the subject's span in the prompt
  (fast-tokenizer offsets), captured during the prefill pass of greedy generation, in the model's bfloat16.
  Each tokenizer's default special tokens are kept (Llama and Gemma add BOS; Qwen does not).
- **Recall and success.** Greedy decoding, 8 new tokens. The continuation, stripped of leading whitespace and
  Unicode punctuation and lowercased, must start with the lowercased answer (a prefix rule: " Parisian" counts
  for "Paris").
- **Splits.** Assigned once over all subjects (casefolded, stripped), 60/20/20 by subject count, seed 0. A
  pair's split is this assignment restricted to the facts both models recall. Training facts are capped at
  5,000 per pair (not binding in Milestone 1).
- **Pairing.** For each donor fact (s, o) in a split, one recipient fact (s', o') from the same relation and split
  with o' ≠ o, drawn with a fixed seed; donors without an eligible partner are skipped and their count reported.
- **Selection.** The layer pair maximizing validation transfer accuracy; ties go to the lowest (ℓA, ℓB).
- **Self-swap reference.** Reported on test both at the ℓB that maximizes validation self-swap accuracy and at
  the selected ℓB of the cross-model map.
- **Controls.** Random semi-orthogonal map (5 seeds; Procrustes means and scale), Procrustes on shuffled
  correspondences, recipient training mean, no swap. "Best control" is the maximum over the random seeds'
  accuracies and the other three controls.
- **Procrustes rank.** With n_train below min(d_A, d_B), the rotation is unique only on the training span; the
  full rotation (primary) uses the SVD's completion, and a span-restricted variant (exploratory, see
  DEVIATIONS.md) sets components outside the span to the recipient mean.
- **Noise floor.** The test set at the selected layer pair is re-evaluated with a different batch size; the share
  of per-fact outcomes that flip is reported, and a run is flagged when it exceeds 2%.
- **Numerics.** Models in bfloat16; keys cached as float16 (exact for bfloat16 values in range, overflow is an
  error); all maps, SVDs and statistics in float64 on CPU.
