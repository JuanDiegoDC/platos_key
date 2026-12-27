# Block L: two checks prompted by Vivien Cheng's reply (exploratory, after Milestone 3)

Definitions and the reading of both checks were written before computing, in `notes/m3x_blockl_spec.md`. Saved runs only; no GPU.

## 1. Do donor keys recover answers the map never saw?

Not-stored facts (the recipient fails all three storage checks) of the 12 Milestone 3 pairs, map A at its selected cell. An answer is *seen* if it equals, after lower-casing, the answer of at least one of the pair's training facts, the facts the map was fitted on.

| Not-stored facts | n | Donor key (transfer) | Recipient's own key (self-swap) | Transfer − self-swap (points) |
|---|---|---|---|---|
| All (as in the paper) | 480 | 16.7% (13.1–20.1) | 1.0% (0.2–2.1) | 15.6 (12.2–19.2) |
| Answer seen in map fitting | 289 | 25.3% (20.5–30.3) | 1.0% (0.0–2.4) | 24.2 (19.3–29.1) |
| Answer never seen | 191 | 3.7% (1.0–6.6) | 1.0% (0.0–2.6) | 2.6 (0.5–4.9) |
| Never seen, first word too | 172 | 4.1% (1.2–7.5) | 1.2% (0.0–2.9) | 2.9 (0.6–5.3) |

95% intervals: bootstrap over (recipient, fact) clusters, 1,000 resamples, seed 0. The first row reproduces the paper's 80 of 480.

**Reading, fixed in advance:** the recovery holds for unseen answers, because the interval for transfer − self-swap on unseen answers lies above zero. The effect that survives is small: most of the recovery needs the answer to be among the map's training facts.

With Llama-3.1-8B as donor (the three pairs of the committed reading): unseen 4 of 149 (2.7%), seen 50 of 192 (26.0%).

**Descriptive, added after seeing the result.** 89 of the 191 unseen facts have person, Pokémon or superhero answers (person_mother 66, person_father 12, pokemon_evolutions 6, superhero_archnemesis 4, superhero_person 1), and none of them transferred. In the relations that have both kinds of fact, unseen answers transferred 7 of 102 times (6.9%) against 73 of 289 (25.3%) for seen answers; the seen rate reweighted to the unseen facts' mix of relations is 16.0%. Per-relation counts: `q1_by_relation.csv`.

## 2. Does centring move mutual kNN's peak into the first 5% of depth?

No. With each model's training mean subtracted (k = 10, cosine, validation facts), the highest cell lies in the first 5% of recipient depth in 0 of the 12 Milestone 2 pairs (donor depth: 0 of 12); its depths range from 0.21 to 0.96. The raw surfaces reproduce the saved peaks in all 12 pairs.

**Reading, fixed in advance:** centring does not explain the difference from Plato's Key. Per-pair cells: `q2_centred_mknn.csv`.

Files: `summary.json`, `q1_pooled.csv`, `q1_not_stored_facts.csv`, `q1_by_relation.csv`, `q2_centred_mknn.csv`, `q2_centred_mknn.json`, `config.yaml`, `meta.json`.
