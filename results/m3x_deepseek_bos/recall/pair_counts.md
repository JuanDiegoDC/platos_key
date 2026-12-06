# Recall counts

Primary facts: 9032. Exploratory facts (relations below 20 effective answers, not used in any primary analysis): 2652.

## Per model (primary facts)

| model | recalled | recall | counterfact recalled | lre recalled | train | val | test | exploratory recalled |
|---|---|---|---|---|---|---|---|---|
| deepseek-7b | 2104 | 23.3% | 757/5119 (14.8%) | 1347/3913 (34.4%) | 1206 | 456 | 442 | 588 |

## Per pair, primary facts (flags: shared < 1500, test < 200)

Chance = sum of p_o^2 over the pair's test answers (pooled; and within relation, weighted by test facts, which matches the same-relation pairing).

| pair | shared | counterfact | lre | train | val | test | chance (pooled) | chance (within relation) | exploratory shared | flags |
|---|---|---|---|---|---|---|---|---|---|---|

## Per relation (shared primary facts per pair)

