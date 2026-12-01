# Recall counts

Total facts: 6565

## Per model

| model | recalled | recall | train | val | test |
|---|---|---|---|---|---|
| granite-3.1-2b | 1443 | 22.0% | 865 | 298 | 280 |
| llama-3.2-3b | 2015 | 30.7% | 1189 | 416 | 410 |
| qwen2.5-1.5b | 1151 | 17.5% | 673 | 257 | 221 |

## Per pair (flags: shared < 1500, test < 200)

| pair | shared | train | val | test | flags |
|---|---|---|---|---|---|
| granite-3.1-2b|llama-3.2-3b | 1177 | 706 | 239 | 232 | shared<1500 |
| granite-3.1-2b|qwen2.5-1.5b | 842 | 507 | 174 | 161 | shared<1500 test<200 |
| llama-3.2-3b|qwen2.5-1.5b | 1036 | 604 | 227 | 205 | shared<1500 |

## Per relation (shared facts per pair)

| relation | granite-3.1-2b|llama-3.2-3b | granite-3.1-2b|qwen2.5-1.5b | llama-3.2-3b|qwen2.5-1.5b |
|---|---|---|---|
| city_in_country | 1 | 0 | 0 |
| company_hq | 227 | 160 | 193 |
| country_capital_city | 22 | 16 | 16 |
| country_currency | 2 | 2 | 2 |
| country_largest_city | 22 | 17 | 17 |
| food_from_country | 9 | 1 | 3 |
| landmark_in_country | 428 | 343 | 384 |
| person_band_lead_singer | 3 | 1 | 1 |
| person_father | 56 | 8 | 10 |
| person_mother | 14 | 3 | 2 |
| person_occupation | 20 | 14 | 13 |
| person_university | 7 | 2 | 3 |
| pokemon_evolutions | 15 | 2 | 3 |
| product_by_company | 232 | 204 | 213 |
| star_constellation | 110 | 64 | 175 |
| superhero_archnemesis | 0 | 1 | 0 |
| superhero_person | 9 | 4 | 1 |
