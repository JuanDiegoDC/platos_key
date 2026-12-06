# Position-0 keys in the four Milestone 3 models — exploratory (after Milestone 3)

Position 0 = the last subject token is the first token of the model's sequence. Ratio = key norm over the median norm of the model's training keys at the layer. Source: cached keys of Block H (`results/m3_keys`), sweeps `results/m3_sweep`.

## Position-0 facts per model (recalled primary facts)

| model | train | val | test | position-0 training subjects |
|---|---|---|---|---|
| llama-3.1-8b | 0 of 1735 | 0 of 619 | 0 of 634 | – |
| olmo-2-7b | 8 of 1170 | 0 of 418 | 2 of 419 | Scotland (cf_capital), Israel (cf_capital), Pizza (food_from_country), Registro (landmark_in_country), Batman (person_father), Apollo (person_father), Apollo (person_mother), Batman (superhero_person) |
| deepseek-7b | 3 of 1075 | 0 of 409 | 0 of 384 | Portugal (cf_capital), Israel (cf_capital), Olot (landmark_in_country) |
| qwen3-8b | 10 of 953 | 0 of 352 | 1 of 334 | Scotland (cf_capital), Israel (cf_capital), BP (company_hq), Pizza (food_from_country), Batman (person_father), Prince (person_father), Apollo (person_father), Batman (person_mother), Apollo (person_mother), Batman (superhero_person) |

## Norm ratio of position-0 training keys per grid layer (min / median / max)

| layer | llama-3.1-8b | olmo-2-7b | deepseek-7b | qwen3-8b |
|---|---|---|---|---|
| 0 | – | 1.3 / 1.6 / 1.8 | 1.0 / 1.1 / 1.1 | 1.3 / 1.8 / 1.9 |
| 2 | – | 1.0 / 1.2 / 1.3 | 125.3 / 131.0 / 134.1 | 1.7 / 2.2 / 2.3 |
| 4 | – | 0.7 / 0.9 / 0.9 | 94.8 / 99.3 / 101.6 | 1.5 / 1.5 / 1.6 |
| 6 | – | 0.5 / 0.6 / 0.6 | 68.4 / 71.6 / 73.3 | 162.5 / 176.0 / 182.8 |
| 8 | – | 0.4 / 0.4 / 0.5 | 49.7 / 52.1 / 53.3 | 134.7 / 145.9 / 151.5 |
| 10 | – | 0.4 / 0.4 / 0.4 | 39.0 / 40.9 / 41.8 | 119.6 / 129.5 / 134.5 |
| 12 | – | 0.3 / 0.3 / 0.3 | 34.0 / 35.6 / 36.4 | 105.9 / 114.8 / 119.2 |
| 14 | – | 0.3 / 0.3 / 0.3 | 27.7 / 29.0 / 29.7 | 96.0 / 104.0 / 108.0 |
| 16 | – | 0.3 / 0.3 / 0.3 | 22.9 / 23.9 / 24.5 | 88.6 / 95.7 / 99.2 |
| 18 | – | 0.3 / 0.3 / 0.3 | 18.1 / 18.9 / 19.4 | 79.4 / 85.7 / 88.9 |
| 20 | – | 0.3 / 0.3 / 0.3 | 13.8 / 14.4 / 14.8 | 64.9 / 70.0 / 72.6 |
| 22 | – | 0.2 / 0.2 / 0.2 | 10.5 / 11.0 / 11.3 | 51.6 / 55.7 / 57.7 |
| 24 | – | 0.2 / 0.2 / 0.2 | 8.1 / 8.5 / 8.7 | 35.7 / 38.5 / 39.9 |
| 26 | – | 0.2 / 0.2 / 0.2 | 7.0 / 7.3 / 7.5 | 27.1 / 29.2 / 30.3 |
| 28 | – | 0.2 / 0.2 / 0.2 | 1.1 / 1.1 / 1.1 | 21.1 / 22.8 / 23.6 |
| 30 | – | 0.2 / 0.2 / 0.2 |  | 14.8 / 16.0 / 16.6 |
| 32 |  |  |  | 11.2 / 12.1 / 12.5 |
| 34 |  |  |  | 3.8 / 4.1 / 4.2 |

Summary over grid layers:

| model | position-0 training keys | grid layers | layers where every position-0 key > 5× | layers where every position-0 key ≥ 10× | median over layers of the median ratio |
|---|---|---|---|---|---|
| llama-3.1-8b | 0 | 16 | – | – | – |
| olmo-2-7b | 8 | 16 | 0 | 0 | 0.3 |
| deepseek-7b | 3 | 15 | 13 | 11 | 23.9 |
| qwen3-8b | 10 | 18 | 14 | 14 | 47.1 |

## Training facts map A drops at its selected cell

| pair | cell | training facts | dropped | flagged on donor side | flagged on recipient side | dropped whose triggering key is at position 0 |
|---|---|---|---|---|---|---|
| llama-3.1-8b__to__olmo-2-7b | (20, 8) | 938 | 0 | 0 | 0 | 0 |
| llama-3.1-8b__to__deepseek-7b | (20, 8) | 907 | 3 | 0 | 3 | 2 |
| llama-3.1-8b__to__qwen3-8b | (20, 14) | 795 | 7 | 0 | 7 | 7 |
| olmo-2-7b__to__llama-3.1-8b | (22, 10) | 938 | 0 | 0 | 0 | 0 |
| olmo-2-7b__to__deepseek-7b | (24, 10) | 771 | 4 | 0 | 4 | 3 |
| olmo-2-7b__to__qwen3-8b | (20, 14) | 693 | 7 | 0 | 7 | 7 |
| deepseek-7b__to__llama-3.1-8b | (18, 10) | 907 | 3 | 3 | 0 | 2 |
| deepseek-7b__to__olmo-2-7b | (24, 8) | 771 | 4 | 4 | 0 | 3 |
| deepseek-7b__to__qwen3-8b | (22, 16) | 647 | 6 | 3 | 4 | 6 |
| qwen3-8b__to__llama-3.1-8b | (32, 10) | 795 | 7 | 7 | 0 | 7 |
| qwen3-8b__to__olmo-2-7b | (30, 8) | 693 | 7 | 7 | 0 | 7 |
| qwen3-8b__to__deepseek-7b | (30, 10) | 647 | 6 | 4 | 3 | 6 |

| pair | fact | relation | triggered by | position (donor / recipient) | norm ratio (donor / recipient) |
|---|---|---|---|---|---|
| llama-3.1-8b__to__deepseek-7b | Portugal | cf_capital | deepseek-7b | 2 / 0 | 1.1 / 53.6 |
| llama-3.1-8b__to__deepseek-7b | Lancaster Newspapers, Inc. | cf_headquarters_location | deepseek-7b | 10 / 9 | 1.0 / 74.1 |
| llama-3.1-8b__to__deepseek-7b | Olot | landmark_in_country | deepseek-7b | 2 / 0 | 1.0 / 52.4 |
| llama-3.1-8b__to__qwen3-8b | BP | company_hq | qwen3-8b | 1 / 0 | 1.0 / 99.2 |
| llama-3.1-8b__to__qwen3-8b | Pizza | food_from_country | qwen3-8b | 1 / 0 | 1.0 / 102.6 |
| llama-3.1-8b__to__qwen3-8b | Batman | person_father | qwen3-8b | 1 / 0 | 1.0 / 108.6 |
| llama-3.1-8b__to__qwen3-8b | Apollo | person_father | qwen3-8b | 1 / 0 | 1.0 / 97.9 |
| llama-3.1-8b__to__qwen3-8b | Batman | person_mother | qwen3-8b | 1 / 0 | 1.0 / 108.6 |
| llama-3.1-8b__to__qwen3-8b | Apollo | person_mother | qwen3-8b | 1 / 0 | 1.0 / 97.9 |
| llama-3.1-8b__to__qwen3-8b | Batman | superhero_person | qwen3-8b | 1 / 0 | 1.0 / 107.3 |
| olmo-2-7b__to__deepseek-7b | Portugal | cf_capital | deepseek-7b | 1 / 0 | 0.9 / 41.9 |
| olmo-2-7b__to__deepseek-7b | Israel | cf_capital | deepseek-7b | 0 / 0 | 0.2 / 39.1 |
| olmo-2-7b__to__deepseek-7b | Lancaster Newspapers, Inc. | cf_headquarters_location | deepseek-7b | 9 / 9 | 0.9 / 57.9 |
| olmo-2-7b__to__deepseek-7b | Olot | landmark_in_country | deepseek-7b | 1 / 0 | 0.9 / 41.0 |
| olmo-2-7b__to__qwen3-8b | Scotland | cf_capital | qwen3-8b | 0 / 0 | 0.3 / 106.6 |
| olmo-2-7b__to__qwen3-8b | Israel | cf_capital | qwen3-8b | 0 / 0 | 0.3 / 106.6 |
| olmo-2-7b__to__qwen3-8b | Pizza | food_from_country | qwen3-8b | 0 / 0 | 0.3 / 102.6 |
| olmo-2-7b__to__qwen3-8b | Batman | person_father | qwen3-8b | 0 / 0 | 0.3 / 108.7 |
| olmo-2-7b__to__qwen3-8b | Apollo | person_father | qwen3-8b | 0 / 0 | 0.3 / 97.9 |
| olmo-2-7b__to__qwen3-8b | Apollo | person_mother | qwen3-8b | 0 / 0 | 0.3 / 97.9 |
| olmo-2-7b__to__qwen3-8b | Batman | superhero_person | qwen3-8b | 0 / 0 | 0.3 / 107.3 |
| deepseek-7b__to__llama-3.1-8b | Portugal | cf_capital | deepseek-7b | 0 / 2 | 19.4 / 1.0 |
| deepseek-7b__to__llama-3.1-8b | Lancaster Newspapers, Inc. | cf_headquarters_location | deepseek-7b | 9 / 10 | 26.8 / 0.9 |
| deepseek-7b__to__llama-3.1-8b | Olot | landmark_in_country | deepseek-7b | 0 / 2 | 19.0 / 1.0 |
| deepseek-7b__to__olmo-2-7b | Portugal | cf_capital | deepseek-7b | 0 / 1 | 8.7 / 1.0 |
| deepseek-7b__to__olmo-2-7b | Israel | cf_capital | deepseek-7b | 0 / 0 | 8.1 / 0.4 |
| deepseek-7b__to__olmo-2-7b | Lancaster Newspapers, Inc. | cf_headquarters_location | deepseek-7b | 9 / 9 | 12.0 / 0.7 |
| deepseek-7b__to__olmo-2-7b | Olot | landmark_in_country | deepseek-7b | 0 / 1 | 8.5 / 1.0 |
| deepseek-7b__to__qwen3-8b | Portugal | cf_capital | deepseek-7b | 0 / 1 | 11.3 / 1.1 |
| deepseek-7b__to__qwen3-8b | Israel | cf_capital | deepseek-7b and qwen3-8b | 0 / 0 | 10.5 / 98.5 |
| deepseek-7b__to__qwen3-8b | Olot | landmark_in_country | deepseek-7b | 0 / 1 | 11.0 / 1.0 |
| deepseek-7b__to__qwen3-8b | Batman | person_father | qwen3-8b | 1 / 0 | 1.0 / 100.2 |
| deepseek-7b__to__qwen3-8b | Batman | person_mother | qwen3-8b | 1 / 0 | 1.0 / 100.2 |
| deepseek-7b__to__qwen3-8b | Batman | superhero_person | qwen3-8b | 1 / 0 | 1.0 / 99.0 |
| qwen3-8b__to__llama-3.1-8b | BP | company_hq | qwen3-8b | 0 / 1 | 11.5 / 1.1 |
| qwen3-8b__to__llama-3.1-8b | Pizza | food_from_country | qwen3-8b | 0 / 1 | 11.8 / 1.1 |
| qwen3-8b__to__llama-3.1-8b | Batman | person_father | qwen3-8b | 0 / 1 | 12.5 / 1.1 |
| qwen3-8b__to__llama-3.1-8b | Apollo | person_father | qwen3-8b | 0 / 1 | 11.3 / 1.0 |
| qwen3-8b__to__llama-3.1-8b | Batman | person_mother | qwen3-8b | 0 / 1 | 12.5 / 1.1 |
| qwen3-8b__to__llama-3.1-8b | Apollo | person_mother | qwen3-8b | 0 / 1 | 11.3 / 1.0 |
| qwen3-8b__to__llama-3.1-8b | Batman | superhero_person | qwen3-8b | 0 / 1 | 12.3 / 1.1 |
| qwen3-8b__to__olmo-2-7b | Scotland | cf_capital | qwen3-8b | 0 / 0 | 16.3 / 0.4 |
| qwen3-8b__to__olmo-2-7b | Israel | cf_capital | qwen3-8b | 0 / 0 | 16.3 / 0.4 |
| qwen3-8b__to__olmo-2-7b | Pizza | food_from_country | qwen3-8b | 0 / 0 | 15.7 / 0.4 |
| qwen3-8b__to__olmo-2-7b | Batman | person_father | qwen3-8b | 0 / 0 | 16.6 / 0.4 |
| qwen3-8b__to__olmo-2-7b | Apollo | person_father | qwen3-8b | 0 / 0 | 15.0 / 0.5 |
| qwen3-8b__to__olmo-2-7b | Apollo | person_mother | qwen3-8b | 0 / 0 | 15.0 / 0.5 |
| qwen3-8b__to__olmo-2-7b | Batman | superhero_person | qwen3-8b | 0 / 0 | 16.4 / 0.4 |
| qwen3-8b__to__deepseek-7b | Portugal | cf_capital | deepseek-7b | 1 / 0 | 1.0 / 41.9 |
| qwen3-8b__to__deepseek-7b | Israel | cf_capital | qwen3-8b and deepseek-7b | 0 / 0 | 16.2 / 39.1 |
| qwen3-8b__to__deepseek-7b | Olot | landmark_in_country | deepseek-7b | 1 / 0 | 0.9 / 40.9 |
| qwen3-8b__to__deepseek-7b | Batman | person_father | qwen3-8b | 0 / 1 | 16.5 / 1.2 |
| qwen3-8b__to__deepseek-7b | Batman | person_mother | qwen3-8b | 0 / 1 | 16.5 / 1.2 |
| qwen3-8b__to__deepseek-7b | Batman | superhero_person | qwen3-8b | 0 / 1 | 16.3 / 1.2 |
