# Two checks prompted by Vivien Cheng's reply (19 Dec 2026): definitions and reading, written before computing

Edited on 27 Dec 2026, before the repository was made public: the two sentences that quoted or relayed a private
email (under Q1 and Q2) were reworded. The definitions and readings are unchanged. `results/m3x_blockl/config.yaml`
records the sha256 of the file as it was when the checks were computed
(fc0cfc21559ca3a01104369b3767771214d577441bd4a0d16b186bd7215451d8); the author keeps that version.

Label: exploratory (after Milestone 3). Both checks were decided after the data existed and use saved runs only
(no GPU, no new forward passes). Nothing here changes a registered number.

## Q1. Does the donor key's recovery on not-stored facts hold for answers the map never saw?

Her question: does the result hold for answers that are not among the facts the map was fitted on?

- Facts: the donor-only facts of the 12 Milestone 3 pairs in `results/m3x_answer/<pair>/cell_outcomes.parquet`
  (map A at its selected cell), group `not_stored` (`stored == False`: the recipient fails the three storage checks).
- Training facts of a pair's map: primary facts in the `train` split that both models recall
  (`results/m3_recall/<model>/recall.parquet`). This is the set map A is fitted from before its outlier rule; the
  5,000 cap does not bind (647 to 938 training facts per pair, `results/m3_recall/pair_counts.md`). The few training
  facts the outlier rule drops still count as seen, which can only make the unseen subset stricter.
- Answer normalisation: the object with surrounding whitespace stripped, lower-cased.
- Unseen (primary): the fact's normalised answer equals no training fact's normalised answer, in any relation.
- Unseen, strict (secondary): in addition, the answer's first word is the first word of no training answer
  (guards against answers that share a leading token, such as "New York" and "New Delhi").
- Measures, as in `scripts/paper_answer_pooled.py` (its functions are reused): pooled transfer rate, self-swap rate
  (the recipient's own key), best control, and transfer minus self-swap, each with a 95% bootstrap interval that
  resamples (recipient, fact) clusters 1,000 times with seed 0; for all 12 pairs and for the 3 pairs with
  Llama-3.1-8B as donor.
- Reproduction check first: all not-stored facts must give 80 of 480, as in the paper.
- Reading, fixed now:
  - The recovery holds for unseen answers if transfer minus self-swap on unseen not-stored facts (all 12 pairs) has a
    95% interval above zero.
  - It depends on answers seen in fitting if that interval includes zero while the seen subset's interval lies above
    zero.
  - With fewer than 50 unseen not-stored facts in all 12 pairs, the result is descriptive only.

## Q2. Where does mutual kNN peak when the keys are centred?

Plato's Key computes mutual kNN on centred representations and reports where it peaks in recipient depth (as its
preprint, arXiv:2612.33762, now states). Our raw mutual kNN (k = 10, cosine, no centring) never peaked in the first
5% (`results/m2x/mknn_peak`).

- Surfaces: `results/m2_analysis/p1/<pair>/similarity_surfaces.parquet`, measure `mknn` (k = 10, cosine, validation
  facts), version `centered` (each model's training mean subtracted), computed in step 06 as one of Registration 2's
  secondary versions. Pairs step 06 did not run use the transposed surface of the reverse direction, as before.
- Readout: the same as `scripts/m2x_cpu.py` `cmd_mknnpeak`, with version `centered` in place of `raw`: the highest
  cell (ties to the lowest layers), its relative depths (l + 1) / n_layers, the centroid of cells at or above 90% of
  the maximum, and whether the recipient depth is at most 0.05.
- Reproduction check first: the raw version must give the argmax cells saved in `results/m2x/mknn_peak/mknn_peak.json`.
- Reading, fixed now: centring explains the difference from Plato's Key if the centred highest cell lies in the first
  5% of recipient depth in 7 or more of the 12 pairs.
