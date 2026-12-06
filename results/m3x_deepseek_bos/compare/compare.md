# DeepSeek with its configured start token — exploratory (after Milestone 3)

Start token `<｜begin▁of▁sentence｜>` (id 100000; bos_token of tokenizer_config.json; id from added_tokens of tokenizer.json). Identity-patch check with the variant: pass (default attention).

| DeepSeek tokenization | recalled primary facts | recall % | recalled facts at position 0 | smallest subject position |
|---|---|---|---|---|
| default (no start token), Milestone 3 | 1868 of 9032 | 20.7 | 3 | 0 |
| start token prepended, Block I | 2104 of 9032 | 23.3 | 0 | 1 |

Recalled under both tokenizations: 1639; lost with the start token: 229; gained: 465.

| pair | tokenization | shared facts | test pairs (facts) | DeepSeek position-0 training facts | dropped by A (position 0) | A: cell, test % [95% CI] | F: cell, test % [95% CI] | gain (points) | val gain at A's cell | Δ [95% CI] | ρ_T |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llama-3.1-8b__to__deepseek-7b | default (no start token), Milestone 3 | 1578 | 322 (325) | 2 | 3 (2) | (20, 8) 46.6 [41.6, 51.9] | (20, 12) 38.2 [33.5, 43.8] | +8.4 | +4.9 | +0.379 [+0.337, +0.457] | 0.972 |
| llama-3.1-8b__to__deepseek-7b | start token prepended, Block I | 1777 | 373 (374) | 0 | 2 (0) | (22, 10) 39.1 [34.0, 44.2] | (20, 8) 36.2 [30.6, 41.3] | +2.9 | +7.1 | +0.317 [+0.290, +0.382] | 0.959 |
| deepseek-7b__to__llama-3.1-8b | default (no start token), Milestone 3 | 1578 | 322 (325) | 2 | 3 (2) | (18, 10) 41.3 [36.3, 46.9] | (22, 10) 37.3 [32.3, 42.9] | +4.0 | +11.9 | +0.470 [+0.360, +0.488] | 0.897 |
| deepseek-7b__to__llama-3.1-8b | start token prepended, Block I | 1777 | 373 (374) | 0 | 2 (0) | (22, 10) 42.1 [37.3, 47.2] | (24, 10) 40.2 [35.1, 45.0] | +1.9 | +1.3 | +0.436 [+0.351, +0.491] | 0.901 |

| pair | tokenization | self-swap ref. % | best control % | chance % | criteria | noise floor (batch 1) | seeded completion at A's cell % | template cell % | cells where A ≠ F |
|---|---|---|---|---|---|---|---|---|---|
| llama-3.1-8b__to__deepseek-7b | default (no start token), Milestone 3 | 54.0 | 1.2 | 3.2 | pass | 2 of 322 | 34.5 | 41.9 | 224 of 240 |
| llama-3.1-8b__to__deepseek-7b | start token prepended, Block I | 49.6 | 0.8 | 2.8 | pass | 6 of 373 | 31.4 | 37.8 | 224 of 240 |
| deepseek-7b__to__llama-3.1-8b | default (no start token), Milestone 3 | 57.5 | 1.2 | 3.2 | pass | 3 of 322 | 30.7 | 38.5 | 224 of 240 |
| deepseek-7b__to__llama-3.1-8b | start token prepended, Block I | 52.5 | 0.5 | 2.8 | pass | 3 of 373 | 41.8 | 40.8 | 224 of 240 |

Training facts map A drops at its selected cell:

| pair | tokenization | fact | relation | triggered by | position (donor / recipient) | norm ratio (donor / recipient) |
|---|---|---|---|---|---|---|
| llama-3.1-8b__to__deepseek-7b | default (no start token), Milestone 3 | Portugal | cf_capital | deepseek-7b | 2 / 0 | 1.1 / 53.6 |
| llama-3.1-8b__to__deepseek-7b | default (no start token), Milestone 3 | Lancaster Newspapers, Inc. | cf_headquarters_location | deepseek-7b | 10 / 9 | 1.0 / 74.1 |
| llama-3.1-8b__to__deepseek-7b | default (no start token), Milestone 3 | Olot | landmark_in_country | deepseek-7b | 2 / 0 | 1.0 / 52.4 |
| deepseek-7b__to__llama-3.1-8b | default (no start token), Milestone 3 | Portugal | cf_capital | deepseek-7b | 0 / 2 | 19.4 / 1.0 |
| deepseek-7b__to__llama-3.1-8b | default (no start token), Milestone 3 | Lancaster Newspapers, Inc. | cf_headquarters_location | deepseek-7b | 9 / 10 | 26.8 / 0.9 |
| deepseek-7b__to__llama-3.1-8b | default (no start token), Milestone 3 | Olot | landmark_in_country | deepseek-7b | 0 / 2 | 19.0 / 1.0 |
| llama-3.1-8b__to__deepseek-7b | start token prepended, Block I | Lancaster Newspapers, Inc. | cf_headquarters_location | deepseek-7b | 10 / 10 | 1.0 / 57.4 |
| llama-3.1-8b__to__deepseek-7b | start token prepended, Block I | TransGaming Inc. | company_hq | deepseek-7b | 5 / 5 | 1.0 / 58.3 |
| deepseek-7b__to__llama-3.1-8b | start token prepended, Block I | Lancaster Newspapers, Inc. | cf_headquarters_location | deepseek-7b | 10 / 10 | 16.3 / 0.9 |
| deepseek-7b__to__llama-3.1-8b | start token prepended, Block I | TransGaming Inc. | company_hq | deepseek-7b | 5 / 5 | 16.6 / 0.8 |
