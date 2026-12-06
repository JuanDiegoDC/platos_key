# Two small checks — exploratory (after Milestone 3)

## Facts the seeded pairing left without a recipient prompt (Milestone 3 pairs)

`pkt.evaluate.make_pairing` gives each donor fact a recipient fact of the same relation and split with a different answer; a fact with no such candidate among the pair's shared facts of that split is skipped.

| pair | split | facts | pairs | unpaired | unpaired facts (relation: subject → answer; same-relation facts in the split) |
|---|---|---|---|---|---|
| llama-3.1-8b__to__olmo-2-7b | val | 343 | 342 | 1 | cf_country: canton of Bolivia → Bolivia (1) |
| llama-3.1-8b__to__olmo-2-7b | test | 341 | 341 | 0 | – |
| llama-3.1-8b__to__deepseek-7b | val | 346 | 344 | 2 | cf_country: canton of Bolivia → Bolivia (1); cf_location_of_formation: Sevendust → Atlanta (1) |
| llama-3.1-8b__to__deepseek-7b | test | 325 | 322 | 3 | cf_location_of_formation: Fucked Up → Toronto (1); person_university: Cindy Crawford → Northwestern University (1); superhero_archnemesis: Vision → Ultron (1) |
| llama-3.1-8b__to__qwen3-8b | val | 282 | 280 | 2 | cf_country: canton of Bolivia → Bolivia (1); cf_location_of_formation: Sevendust → Atlanta (1) |
| llama-3.1-8b__to__qwen3-8b | test | 272 | 269 | 3 | cf_located_in_admin_entity: National Waterfront Museum → Swansea (1); cf_location_of_formation: Def Leppard → Sheffield (1); person_band_lead_singer: John Lennon → The Beatles (1) |
| olmo-2-7b__to__llama-3.1-8b | val | 343 | 342 | 1 | cf_country: canton of Bolivia → Bolivia (1) |
| olmo-2-7b__to__llama-3.1-8b | test | 341 | 341 | 0 | – |
| olmo-2-7b__to__deepseek-7b | val | 295 | 292 | 3 | cf_country: canton of Bolivia → Bolivia (1); cf_location_of_formation: Sevendust → Atlanta (1); superhero_archnemesis: Red Hood → The Joker (1) |
| olmo-2-7b__to__deepseek-7b | test | 276 | 273 | 3 | person_university: Cindy Crawford → Northwestern University (1); pokemon_evolutions: Slowpoke → Slowbro (1); superhero_archnemesis: Vision → Ultron (1) |
| olmo-2-7b__to__qwen3-8b | val | 257 | 254 | 3 | cf_country: canton of Bolivia → Bolivia (1); cf_located_in_admin_entity: Loy Yang Power Station → Victoria (1); superhero_archnemesis: Teenage Mutant Ninja Turtles → Shredder (1) |
| olmo-2-7b__to__qwen3-8b | test | 241 | 236 | 5 | cf_located_in_admin_entity: Llandaff Cathedral → Cardiff (1); cf_location_of_formation: Def Leppard → Sheffield (1); cf_place_of_birth: Adolphe d'Ennery → Paris (2); cf_place_of_birth: Philippe de Broca → Paris (2); person_band_lead_singer: John Lennon → The Beatles (1) |
| deepseek-7b__to__llama-3.1-8b | val | 346 | 344 | 2 | cf_country: canton of Bolivia → Bolivia (1); cf_location_of_formation: Sevendust → Atlanta (1) |
| deepseek-7b__to__llama-3.1-8b | test | 325 | 322 | 3 | cf_location_of_formation: Fucked Up → Toronto (1); person_university: Cindy Crawford → Northwestern University (1); superhero_archnemesis: Vision → Ultron (1) |
| deepseek-7b__to__olmo-2-7b | val | 295 | 292 | 3 | cf_country: canton of Bolivia → Bolivia (1); cf_location_of_formation: Sevendust → Atlanta (1); superhero_archnemesis: Red Hood → The Joker (1) |
| deepseek-7b__to__olmo-2-7b | test | 276 | 273 | 3 | person_university: Cindy Crawford → Northwestern University (1); pokemon_evolutions: Slowpoke → Slowbro (1); superhero_archnemesis: Vision → Ultron (1) |
| deepseek-7b__to__qwen3-8b | val | 243 | 238 | 5 | cf_country: canton of Bolivia → Bolivia (1); cf_located_in_admin_entity: Loy Yang Power Station → Victoria (1); cf_location: Oxford International Film Festival → Oxford (1); cf_location_of_formation: Sevendust → Atlanta (1); country_capital_city: Argentina → Buenos Aires (1) |
| deepseek-7b__to__qwen3-8b | test | 225 | 223 | 2 | person_band_lead_singer: John Lennon → The Beatles (1); pokemon_evolutions: Slowpoke → Slowbro (1) |
| qwen3-8b__to__llama-3.1-8b | val | 282 | 280 | 2 | cf_country: canton of Bolivia → Bolivia (1); cf_location_of_formation: Sevendust → Atlanta (1) |
| qwen3-8b__to__llama-3.1-8b | test | 272 | 269 | 3 | cf_located_in_admin_entity: National Waterfront Museum → Swansea (1); cf_location_of_formation: Def Leppard → Sheffield (1); person_band_lead_singer: John Lennon → The Beatles (1) |
| qwen3-8b__to__olmo-2-7b | val | 257 | 254 | 3 | cf_country: canton of Bolivia → Bolivia (1); cf_located_in_admin_entity: Loy Yang Power Station → Victoria (1); superhero_archnemesis: Teenage Mutant Ninja Turtles → Shredder (1) |
| qwen3-8b__to__olmo-2-7b | test | 241 | 236 | 5 | cf_located_in_admin_entity: Llandaff Cathedral → Cardiff (1); cf_location_of_formation: Def Leppard → Sheffield (1); cf_place_of_birth: Adolphe d'Ennery → Paris (2); cf_place_of_birth: Philippe de Broca → Paris (2); person_band_lead_singer: John Lennon → The Beatles (1) |
| qwen3-8b__to__deepseek-7b | val | 243 | 238 | 5 | cf_country: canton of Bolivia → Bolivia (1); cf_located_in_admin_entity: Loy Yang Power Station → Victoria (1); cf_location: Oxford International Film Festival → Oxford (1); cf_location_of_formation: Sevendust → Atlanta (1); country_capital_city: Argentina → Buenos Aires (1) |
| qwen3-8b__to__deepseek-7b | test | 225 | 223 | 2 | person_band_lead_singer: John Lennon → The Beatles (1); pokemon_evolutions: Slowpoke → Slowbro (1) |

Reasons: only fact of its relation in the split: 60; every other fact of its relation in the split has the same answer: 4.

## Noise floor, llama-3.1-8b → qwen3-8b

`noise_floor.json`: 8 of 269 outcomes changed between batch 64 and batch 1; accuracy 36.1% and 36.1%.

The sweep saved the batch-64 test outcomes per fact (test_outcomes.parquet) and, for the batch-1 run, only the counts in noise_floor.json. The batch-1 per-fact outcomes, logits and margins were not stored, so the 8 facts whose outcome changed cannot be named from saved runs. Not re-run.
