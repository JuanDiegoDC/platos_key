# First-token activations — exploratory (after Milestone 3)

256 primary-fact prompts, the same for all four models; ratio = norm at position 0 over the median norm of positions 1..end, per prompt and layer.

| model | first token | layers | first layer with median ratio > 10 | layers with median ratio > 10 | largest median ratio (layer) | smallest median ratio | largest ratio over prompts and layers | later positions: largest median / largest single ratio |
|---|---|---|---|---|---|---|---|---|
| llama-3.1-8b | start token (e.g. `<|begin_of_text|> <|begin_of_text|> <|begin_of_text|>`) | 32 | 0 | 31 | 289.7 (1) | 2.52 | 327.6 | 1.4 / 2.1 |
| olmo-2-7b | text (e.g. `Red OM Sch`) | 32 | – | 0 | 1.6 (0) | 0.06 | 5.8 | 2.0 / 5.9 |
| deepseek-7b | text (e.g. `Red OM Sch`) | 30 | 1 | 21 | 153.2 (1) | 0.24 | 194.4 | 1.3 / 278.9 |
| qwen3-8b | text (e.g. `Red OM Sch`) | 36 | 6 | 26 | 152.2 (6) | 1.01 | 222.6 | 1.3 / 121.8 |
