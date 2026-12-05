# Toy transformers: read late, write early? — exploratory (after Milestone 2)

Made by scripts/m2x_toy_report.py from results.csv and summary.json of toy/transformer_toy.py (design in its docstring). 2,000 subjects named by two tokens, 4 relations x 50 answers, prompt [BOS, name1, name2, relation]; 8-layer causal transformers of width 128 (A) and 96 (B); swap at name2. Chance for a swap or a probe is 2% (1 of 50 answers).

## Training, probes and knockout

| seed | model | steps | accuracy on all facts | probe accuracy by layer (%) | completion layer | accuracy with relation→name2 attention blocked from layer ℓ upward (%) | reading-finished layer | accuracy with relation→name1 blocked at every layer (%) |
|---|---|---|---|---|---|---|---|---|
| 0 | A | 1000 | 100.0 | 2.4 2.7 2.5 2.6 2.4 2.2 2.6 2.4 | 0 | 7.3 11.7 21.1 31.0 41.8 62.7 94.2 100.0 | 6 | 9.9 |
| 0 | B | 1000 | 100.0 | 2.0 2.3 2.5 2.9 2.8 2.9 2.9 2.9 | 3 | 7.3 11.2 18.4 28.4 44.6 73.2 92.7 99.3 | 6 | 9.7 |
| 1 | A | 1000 | 100.0 | 3.1 2.6 2.5 2.5 2.9 2.6 2.9 2.7 | 0 | 7.1 10.2 15.6 32.8 54.2 78.4 95.4 99.8 | 6 | 12.6 |
| 1 | B | 1000 | 100.0 | 2.3 2.2 2.3 2.5 2.7 2.6 2.9 3.0 | 6 | 6.9 10.1 14.2 30.1 52.3 76.6 93.8 98.3 | 6 | 11.7 |
| 2 | A | 1000 | 100.0 | 1.8 1.9 2.1 2.4 2.8 2.6 3.0 2.6 | 4 | 9.7 12.6 16.7 33.2 59.4 84.2 96.2 99.9 | 6 | 12.4 |
| 2 | B | 1000 | 100.0 | 1.8 1.8 1.9 2.1 2.3 2.9 2.7 3.0 | 5 | 7.7 10.4 19.9 28.7 48.1 72.1 91.4 98.6 | 6 | 10.7 |

## Swap grids

| seed | direction | selected (read, write) | val (%) | test (%) | random rotation, max of 5 (%) | shuffled (%) | recipient mean (%) | peak (read depth, write depth) | Δ [95% CI] | mutual kNN highest cell | mutual kNN peak |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | A→B | (5, 0) | 4.2 | 3.2 | 2.6 | 1.9 | 2.2 | (0.68, 0.12) | +0.55 [+0.25, +0.88] | (0, 1) | (0.56, 0.56) |
| 0 | B→A | (6, 0) | 4.1 | 3.4 | 1.9 | 2.4 | 1.4 | (0.69, 0.12) | +0.56 [+0.13, +0.88] | (1, 0) | (0.56, 0.56) |
| 0 | A→A | (0, 0) | 6.8 | 6.5 | – | – | – | (0.33, 0.12) | +0.21 [+0.00, +0.40] | – | – |
| 0 | B→B | (0, 0) | 7.4 | 5.2 | – | – | – | (0.38, 0.12) | +0.25 [+0.00, +0.44] | – | – |
| 1 | A→B | (7, 0) | 3.2 | 3.4 | 2.4 | 1.8 | 2.1 | (0.69, 0.12) | +0.56 [+0.08, +0.88] | (0, 2) | (0.56, 0.56) |
| 1 | B→A | (5, 0) | 4.2 | 3.4 | 2.9 | 1.6 | 1.7 | (0.88, 0.12) | +0.75 [+0.29, +0.88] | (2, 0) | (0.56, 0.56) |
| 1 | A→A | (1, 0) | 7.9 | 6.5 | – | – | – | (0.38, 0.12) | +0.25 [+0.12, +0.44] | – | – |
| 1 | B→B | (2, 0) | 6.4 | 5.2 | – | – | – | (0.44, 0.12) | +0.31 [+0.12, +0.44] | – | – |
| 2 | A→B | (0, 0) | 4.0 | 2.9 | 2.4 | 1.9 | 2.2 | (0.54, 0.12) | +0.41 [+0.00, +0.88] | (6, 7) | (0.56, 0.56) |
| 2 | B→A | (3, 0) | 4.1 | 3.7 | 2.2 | 1.6 | 2.1 | (0.75, 0.12) | +0.62 [+0.06, +0.81] | (7, 6) | (0.56, 0.56) |
| 2 | A→A | (1, 1) | 7.6 | 6.7 | – | – | – | (0.25, 0.19) | +0.06 [+0.00, +0.34] | – | – |
| 2 | B→B | (4, 0) | 5.9 | 6.2 | – | – | – | (0.46, 0.12) | +0.33 [+0.19, +0.75] | – | – |

## Checks per seed

| seed | direction | Δ > 0 | best write layer ≤ recipient's reading-finished layer | best read layer ≥ donor's completion layer |
|---|---|---|---|---|
| 0 | A→B | yes | yes (0 vs 6) | yes (5 vs 0) |
| 0 | B→A | yes | yes (0 vs 6) | yes (6 vs 3) |
| 1 | A→B | yes | yes (0 vs 6) | yes (7 vs 0) |
| 1 | B→A | yes | yes (0 vs 6) | no (5 vs 6) |
| 2 | A→B | yes | yes (0 vs 6) | no (0 vs 4) |
| 2 | B→A | yes | yes (0 vs 6) | no (3 vs 5) |

## How to read these numbers

- Cross-model test transfer at the selected cell ranges 2.9–3.7% and within-model (identity plus scale) 5.2–6.7%, against a 2% chance rate.
- The best probe accuracy over layers ranges 2.7–3.1% (chance 2%): the completion layer is the first layer within 90% of that maximum, whatever the maximum is.
- With relation→name1 attention blocked at every layer, accuracy on validation facts is 9.7–12.6% (diagnostic outside the Block F list).

![surfaces](surfaces.png)
