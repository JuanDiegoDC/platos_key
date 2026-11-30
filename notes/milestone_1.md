# Milestone 1 notes (in progress: steps 1–3 built, no GPU run yet)

Date: 2026-11-29.

## What was built

- Repository scaffold: `pyproject.toml` (package `pkt` under `src/`), pinned `requirements.txt`
  (torch 2.15.0, transformers 5.24.1, Python 3.11 arm64 from Anaconda; the system `python3` is an
  x86_64 Rosetta build with no torch wheels), configs, data download script pinned to LRE commit
  `1b9ec3cf2b8368e42bde7e80fcef384312a6ec07`.
- `pkt.data`: relation loading, prompt + subject span, one Fact per (relation, subject) with duplicates
  dropped (first kept), subject-level split assignment over the global subject set.
- `pkt.positions`: last-subject-token index from offset mappings; batched left-padded encoding.
- `pkt.models`: loading (bf16, eval, left padding, pad=eos if missing), decoder-block access, block output
  as tensor or tuple.
- `pkt.keys`: hook-based key extraction at every block output; checked float16 conversion.
- `pkt.patching`: greedy decoding with an optional one-shot prefill patch hook.
- `pkt.evaluate`: the recall / success criterion.
- `pkt.run`: run directories with config, git commit, package versions, seed, timing.
- Scripts 01–03. Step 1 has been run (`results/m1_facts`, run id = directory).

## Design choices

- **Global subject splits.** Splits are assigned once over all 5,576 subjects (seed 0) rather than per
  pair, so a subject sits in the same split for every pair and for every per-model probe (Milestone 2);
  otherwise a probe fitted on one pair's train subjects could leak into another pair's test set. A pair's
  split is the global assignment restricted to facts both models recall. The 5,000 training-fact cap is
  applied at fit time (`cap_train`); with 3,957 train facts in total it will not bind in Milestone 1.
- **Same subject across relations shares a split** (key = stripped, casefolded subject string).
- **Keys only for recalled facts** in step 3 (facts a model does not recall never enter any pair);
  `--all` extracts everything.
- **Hook bookkeeping.** transformers 5 leaves its own `output_capturing_hook` on decoder blocks after an
  `output_hidden_states=True` call, so "no hooks left" checks compare against our own handle ids, not
  against an empty hook dict.
- **Float16 cache.** bfloat16 values inside the float16 range convert exactly; the conversion raises on
  NaN/Inf or overflow instead of clipping.

## Data facts (results/m1_facts/summary.json)

6,565 facts, 5,576 subjects, splits train 3,957 / val 1,292 / test 1,316 (approximately 60/20/20 by
subject). 38 duplicate (relation, subject) samples dropped, mostly in `product_by_company` (28) and
`superhero_person` (10). Small relations (capital, largest city, currency, food, band singer) have very
few validation/test facts individually; they only matter pooled across relations.

## Known issues / open items

- `meta-llama/Llama-3.2-3B` tokenizer tests skip until `HF_TOKEN` with granted access is set.
- `toy/toy_platos_key.py` is described in CLAUDE.md as already written but is not in the repository.
- The recall rule is a prefix rule as pre-registered (" Parisian" counts for "Paris"); noted for the paper.
- Steps 4 and 5 (`04_sweep.py`, `05_report_m1.py`), `maps.py`, `metrics.py`, `stats.py` and their tests
  are not written yet.

## Run IDs

- Step 1: `results/m1_facts` (seed 0, LRE commit 1b9ec3c).
