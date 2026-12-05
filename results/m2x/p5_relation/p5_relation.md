# 1e. P5 by relation — exploratory (after Milestone 2)

Transfer peak (Registration 2 definition) and Δ = donor peak depth − recipient peak depth on the validation facts of one relation, for every relation with at least 30 validation pairs in that pair; 95% bootstrap CI over those facts (1,000 resamples). Per-fact outcomes were saved for every cell of all 12 pairs.

| pair | relation | val facts | max transfer (%) | donor peak | recipient peak | Δ [95% CI] |
|---|---|---|---|---|---|---|
| qwen→mistral | all | 276 | | 0.98 | 0.38 | +0.61 [+0.58, +0.66] |
| | cf_country_of_citizenship | 63 | 49.2 | 1.00 | 0.41 | +0.59 [+0.56, +0.62] |
| | company_hq | 57 | 28.1 | 0.98 | 0.36 | +0.62 [+0.54, +0.72] |
| | landmark_in_country | 87 | 31.0 | 0.98 | 0.36 | +0.61 [+0.56, +0.70] |
| qwen→gemma | all | 257 | | 0.96 | 0.40 | +0.56 [+0.51, +0.65] |
| | cf_country_of_citizenship | 48 | 29.2 | 0.98 | 0.50 | +0.48 [+0.42, +0.67] |
| | company_hq | 54 | 31.5 | 1.00 | 0.31 | +0.69 [+0.54, +0.71] |
| | landmark_in_country | 90 | 41.1 | 0.96 | 0.38 | +0.58 [+0.51, +0.61] |
| qwen→falcon | all | 206 | | 0.93 | 0.32 | +0.61 [+0.57, +0.66] |
| | cf_country_of_citizenship | 41 | 39.0 | 0.95 | 0.43 | +0.52 [+0.46, +0.79] |
| | company_hq | 36 | 38.9 | 0.93 | 0.29 | +0.64 [+0.57, +0.71] |
| | landmark_in_country | 82 | 52.4 | 0.92 | 0.33 | +0.59 [+0.55, +0.68] |
| mistral→qwen (excl.) | all | 276 | | 0.69 | 0.67 | +0.02 [-0.21, +0.20] |
| | cf_country_of_citizenship | 63 | 25.4 | 0.76 | 0.69 | +0.07 [-0.11, +0.26] |
| | company_hq | 57 | 7.0 | 0.53 | 0.09 | +0.44 [-0.33, +0.75] |
| | landmark_in_country | 87 | 11.5 | 0.69 | 0.48 | +0.21 [-0.43, +0.61] |
| mistral→gemma | all | 421 | | 0.64 | 0.36 | +0.28 [+0.17, +0.34] |
| | cf_country_of_citizenship | 92 | 63.0 | 0.77 | 0.43 | +0.34 [+0.21, +0.38] |
| | company_hq | 70 | 48.6 | 0.67 | 0.32 | +0.35 [+0.14, +0.42] |
| | landmark_in_country | 87 | 42.5 | 0.70 | 0.35 | +0.36 [+0.26, +0.52] |
| | person_father | 69 | 10.1 | 0.38 | 0.36 | +0.02 [-0.08, +0.35] |
| | person_mother | 39 | 7.7 | 0.72 | 0.17 | +0.55 [+0.04, +0.58] |
| mistral→falcon | all | 250 | | 0.77 | 0.26 | +0.51 [+0.38, +0.56] |
| | cf_country_of_citizenship | 65 | 44.6 | 0.76 | 0.31 | +0.45 [+0.18, +0.53] |
| | company_hq | 40 | 32.5 | 0.78 | 0.26 | +0.52 [+0.37, +0.59] |
| | landmark_in_country | 67 | 44.8 | 0.74 | 0.24 | +0.50 [+0.32, +0.56] |
| gemma→qwen (excl.) | all | 257 | | 0.64 | 0.49 | +0.15 [-0.05, +0.85] |
| | cf_country_of_citizenship | 48 | 31.2 | 0.98 | 0.68 | +0.30 [+0.07, +0.35] |
| | company_hq | 54 | 9.3 | 0.55 | 0.57 | -0.02 [-0.11, +0.90] |
| | landmark_in_country | 90 | 18.9 | 0.60 | 0.61 | -0.01 [-0.03, +0.82] |
| gemma→mistral | all | 421 | | 0.72 | 0.36 | +0.35 [+0.25, +0.46] |
| | cf_country_of_citizenship | 92 | 66.3 | 0.77 | 0.36 | +0.41 [+0.32, +0.54] |
| | company_hq | 70 | 45.7 | 0.56 | 0.30 | +0.26 [-0.08, +0.54] |
| | landmark_in_country | 87 | 48.3 | 0.86 | 0.39 | +0.47 [+0.29, +0.50] |
| | person_father | 69 | 5.8 | 0.53 | 0.18 | +0.35 [+0.01, +0.49] |
| | person_mother | 39 | 5.1 | 0.45 | 0.12 | +0.33 [-0.08, +0.60] |
| gemma→falcon | all | 240 | | 0.71 | 0.28 | +0.44 [+0.26, +0.58] |
| | cf_country_of_citizenship | 60 | 48.3 | 0.87 | 0.33 | +0.54 [+0.40, +0.61] |
| | company_hq | 41 | 22.0 | 0.74 | 0.24 | +0.50 [+0.21, +0.66] |
| | landmark_in_country | 68 | 50.0 | 0.52 | 0.25 | +0.27 [+0.11, +0.54] |
| falcon→qwen (excl.) | all | 206 | | 0.79 | 0.57 | +0.21 [-0.07, +0.39] |
| | cf_country_of_citizenship | 41 | 17.1 | 0.96 | 0.50 | +0.46 [-0.11, +0.46] |
| | company_hq | 36 | 2.8 | 0.55 | 0.24 | +0.31 [-0.23, +0.44] |
| | landmark_in_country | 82 | 9.8 | 0.92 | 0.25 | +0.67 [+0.02, +0.89] |
| falcon→mistral | all | 250 | | 0.95 | 0.39 | +0.57 [+0.50, +0.62] |
| | cf_country_of_citizenship | 65 | 60.0 | 0.96 | 0.41 | +0.56 [+0.53, +0.65] |
| | company_hq | 40 | 30.0 | 0.88 | 0.41 | +0.47 [+0.15, +0.65] |
| | landmark_in_country | 67 | 37.3 | 0.99 | 0.36 | +0.62 [+0.56, +0.70] |
| falcon→gemma | all | 240 | | 0.88 | 0.43 | +0.45 [+0.42, +0.49] |
| | cf_country_of_citizenship | 60 | 50.0 | 0.95 | 0.48 | +0.47 [+0.40, +0.51] |
| | company_hq | 41 | 24.4 | 0.85 | 0.39 | +0.46 [+0.37, +0.56] |
| | landmark_in_country | 68 | 45.6 | 0.90 | 0.38 | +0.52 [+0.43, +0.61] |

Δ > 0 in 38 of 40 (pair, relation) surfaces with a defined peak over all 12 pairs; in 31 of 31 over the nine included pairs.
