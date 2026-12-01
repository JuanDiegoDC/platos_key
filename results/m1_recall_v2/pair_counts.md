# Recall counts

Primary facts: 9032. Exploratory facts (relations below 20 effective answers, not used in any primary analysis): 2652.

## Per model (primary facts)

| model | recalled | recall | counterfact recalled | lre recalled | train | val | test | exploratory recalled |
|---|---|---|---|---|---|---|---|---|
| granite-3.1-2b | 1625 | 18.0% | 603/5119 (11.8%) | 1022/3913 (26.1%) | 950 | 339 | 336 | 415 |
| llama-3.2-3b | 2415 | 26.7% | 1011/5119 (19.7%) | 1404/3913 (35.9%) | 1393 | 508 | 514 | 617 |
| qwen2.5-1.5b | 1210 | 13.4% | 512/5119 (10.0%) | 698/3913 (17.8%) | 709 | 262 | 239 | 452 |

## Per pair, primary facts (flags: shared < 1500, test < 200)

Chance = sum of p_o^2 over the pair's test answers (pooled; and within relation, weighted by test facts, which matches the same-relation pairing).

| pair | shared | counterfact | lre | train | val | test | chance (pooled) | chance (within relation) | exploratory shared | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| granite-3.1-2b|llama-3.2-3b | 1280 | 469 | 811 | 747 | 264 | 269 | 0.0178 | 0.0975 | 364 | shared<1500 |
| granite-3.1-2b|qwen2.5-1.5b | 904 | 346 | 558 | 525 | 197 | 182 | 0.0232 | 0.1150 | 281 | shared<1500 test<200 |
| llama-3.2-3b|qwen2.5-1.5b | 1038 | 405 | 633 | 607 | 221 | 210 | 0.0238 | 0.1070 | 403 | shared<1500 |

## Per relation (shared primary facts per pair)

| relation | granite-3.1-2b|llama-3.2-3b | granite-3.1-2b|qwen2.5-1.5b | llama-3.2-3b|qwen2.5-1.5b |
|---|---|---|---|
| cf_capital | 37 | 44 | 28 |
| cf_country | 4 | 3 | 3 |
| cf_country_of_citizenship | 284 | 205 | 272 |
| cf_headquarters_location | 33 | 29 | 28 |
| cf_located_in_admin_entity | 15 | 7 | 8 |
| cf_location | 36 | 28 | 29 |
| cf_location_of_formation | 3 | 0 | 0 |
| cf_named_after | 2 | 2 | 2 |
| cf_place_of_birth | 29 | 10 | 13 |
| cf_place_of_death | 26 | 18 | 22 |
| company_hq | 227 | 160 | 193 |
| country_capital_city | 22 | 16 | 16 |
| country_largest_city | 22 | 17 | 17 |
| food_from_country | 9 | 1 | 3 |
| landmark_in_country | 428 | 343 | 384 |
| person_band_lead_singer | 4 | 1 | 1 |
| person_father | 56 | 8 | 10 |
| person_mother | 12 | 3 | 2 |
| person_university | 7 | 2 | 3 |
| pokemon_evolutions | 15 | 2 | 3 |
| superhero_archnemesis | 0 | 1 | 0 |
| superhero_person | 9 | 4 | 1 |
