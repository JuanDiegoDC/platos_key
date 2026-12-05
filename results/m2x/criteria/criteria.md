# 1a. Per-pair criteria under each map — exploratory (after Milestone 2)

Test transfer at the validation-selected cell (%), saved Milestone 2 runs. Criteria: > 0, ≥ 10× best control, ≥ 0.5× self-swap reference. p = pass, F = fail.

| pair | 10× control | 0.5× self-swap | primary (seed 0) | completion seed 1 | completion seed 2 | completion seed 3 | completion seed 4 | completion seed 5 | span-restricted | changes |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen→mistral | 10.8 | 21.4 | 23.7 p | 24.5 p | 24.8 p | 25.2 p | 23.0 p | 24.5 p | 24.5 p | – |
| qwen→gemma | 7.5 | 25.5 | 27.7 p | 25.5 p | 25.5 p | 25.5 p | 26.2 p | 27.0 p | 27.7 p | – |
| qwen→falcon | 14.3 | 21.7 | 35.2 p | 33.8 p | 33.3 p | 33.3 p | 33.8 p | 31.9 p | 35.2 p | – |
| mistral→qwen | 3.6 | 18.5 | 6.1 F | 6.1 F | 6.8 F | 5.8 F | 6.5 F | 6.5 F | 8.3 F | – |
| mistral→gemma | 4.7 | 25.5 | 34.4 p | 34.7 p | 34.4 p | 34.4 p | 33.3 p | 36.6 p | 34.9 p | – |
| mistral→falcon | 12.0 | 25.8 | 26.4 p | 26.4 p | 26.4 p | 25.6 F | 26.4 p | 26.4 p | 31.6 p | completion seed 3 |
| gemma→qwen | 3.7 | 23.0 | 13.9 F | 10.9 F | 12.4 F | 12.4 F | 11.6 F | 12.0 F | 15.0 F | – |
| gemma→mistral | 11.8 | 20.4 | 31.6 p | 32.8 p | 32.8 p | 32.1 p | 31.8 p | 31.4 p | 33.0 p | – |
| gemma→falcon | 8.3 | 25.8 | 34.7 p | 32.6 p | 33.9 p | 35.5 p | 33.9 p | 35.5 p | 38.8 p | – |
| falcon→qwen | 4.8 | 20.0 | 11.4 F | 10.5 F | 10.0 F | 10.0 F | 10.0 F | 11.4 F | 13.8 F | – |
| falcon→mistral | 12.0 | 22.6 | 24.4 p | 26.0 p | 24.0 p | 26.0 p | 26.0 p | 23.2 p | 25.2 p | – |
| falcon→gemma | 4.1 | 25.4 | 33.1 p | 34.7 p | 33.9 p | 34.3 p | 32.6 p | 33.9 p | 34.3 p | – |

| | primary (seed 0) | completion seed 1 | completion seed 2 | completion seed 3 | completion seed 4 | completion seed 5 | span-restricted |
|---|---|---|---|---|---|---|---|
| pairs passing (of 12) | 9 | 9 | 9 | 8 | 9 | 9 | 9 |
| Gate 1b (≥ 6) | pass | pass | pass | pass | pass | pass | pass |
