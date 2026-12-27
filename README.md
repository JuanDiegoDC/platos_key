# Read Late, Write Early

Code, registrations, run records and paper for **Read Late, Write Early: Why Geometric Similarity Misses Where One
LLM Can Use Another's Representations**, by Juan Diego Donneys (independent researcher, Panama).

The paper is [`paper/read_late_write_early.pdf`](paper/read_late_write_early.pdf).

The study reimplements Plato's Key (Cheng et al., [arXiv:2612.33762](https://arxiv.org/abs/2612.33762), first
described on the [Hazy Research blog](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)). There, an
orthogonal map and one scale let a language model use another model's hidden state at the last token of a subject as
the key for recalling a fact. We ask why geometric similarity between the two models' hidden states fails to predict
the layers where this works, and what predicts them instead.

## Findings

Eight base models of 7–9B parameters (24 directed pairs), in studies registered on OSF before their models were run:

- **Transfer is directional.** In every pair the donor's key works best read late (peak relative depth 0.62–0.89,
  median 0.75) and written early into the recipient (0.30–0.46, median 0.35).
- **A symmetric similarity score cannot find these layers.** A score that is the same in both directions must miss
  both transfer peaks by at least half their distance; mutual nearest neighbours and CKA sit on this bound. Linear
  predictivity, a directional score, runs against transfer: its Spearman correlation with transfer across layer pairs
  is negative in 23 of 24 pairs (median −0.22).
- **Relative depth predicts them.** A depth template frozen before four new models were run predicts their transfer
  surfaces (median Spearman ρ 0.93, against 0.14 for mutual nearest neighbours) and picks layers that keep a median
  0.96 of the transfer found by search.
- **Replication.** On the four Milestone 3 models, all 12 directed pairs meet the registered criteria: median test
  transfer 41.8% (29.7–46.6%), a median 0.81 of the recipient's own-key reference, best control at most 1.5%.
- **Answers the recipient does not store (exploratory).** Late donor keys made recipients produce answers that, by
  three checks, they do not store in 16.7% of such facts (80 of 480), against 1.0% with their own keys. Most were
  answers the map was fitted on: 25.3% for answers seen in fitting, 3.7% for answers it never saw.
- Three registered mechanisms based on low-variance directions failed. Giant activations on the first token explain
  the pairs where the map broke.

Models: Qwen2.5-7B, Mistral-7B-v0.3, Gemma-2-9B and Falcon3-7B (Milestone 2); Llama-3.1-8B, OLMo-2-7B,
DeepSeek-LLM-7B and Qwen3-8B (Milestone 3). Milestone 1 replicated the method on Qwen2.5-1.5B, Granite-3.1-2B and
Llama-3.2-3B. Facts come from the LRE relations (Hernandez et al., 2024) and CounterFact (Meng et al., 2022).

## Registrations and deviations

| | Study | Filed | OSF | Text |
|---|---|---|---|---|
| Registration 1 | Milestone 1: replication on three 1.5–3B models | 1 Dec 2026 | https://osf.io/zb4pu | `PREREGISTRATION.md` |
| Registration 2 | Milestone 2: four 7–9B models, 12 directed pairs | 3 Dec 2026 | https://osf.io/vw5d4 | `PREREGISTRATION_2.md` |
| Registration 3 | Milestone 3: four new 7–9B models, frozen depth template | 6 Dec 2026 | https://osf.io/d37us | `PREREGISTRATION_3.md` |

Each registration was filed before any model of its study was run. Departures are never written into the
registration files; each is logged in `DEVIATIONS.md` with its date and reason. Analyses added after a study are
labelled exploratory in the paper, the notes and the run records.

## Reproducing the paper

Every number in the paper is a LaTeX macro in `paper/numbers.tex`, written by `scripts/paper_numbers.py` from saved
runs, with its source as a comment beside it. The tables and figures are drawn from the CSV files in `paper/data/`.
From a fresh clone, on a CPU, with numpy, pandas, scipy and matplotlib:

```bash
python scripts/paper_numbers.py           # paper/numbers.tex and paper/tables/
python paper/figures/make_figures.py      # the seven figures, from paper/data/
cd paper && latexmk -pdf preprint.tex     # the paper (copied to paper/read_late_write_early.pdf)
```

`paper/data/` is itself written from `results/` by `scripts/m3x_figdata.py`, `scripts/paper_answer_pooled.py` and
`scripts/m3x_blockj.py`. These run in the project environment below, and some steps of `m3x_blockj.py` read the
cached keys, which the GPU pipeline recomputes.

## Running the experiments

```bash
python3.11 -m venv .venv                  # any Python >= 3.11 with torch wheels
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
scripts/00_download_data.sh               # LRE relations and CounterFact at pinned versions
export HF_TOKEN=...                       # gated models (Llama, Gemma)
.venv/bin/pytest                          # all tests except the GPU ones run on a CPU
```

The model runs need one GPU with 48–80 GB (A100, H100 or L40S). `notes/gpu_runbook.md` sets up the machine and runs
Milestone 1; the `scripts/m2_run_*.sh` and `scripts/m3_run_*.sh` drivers run the later milestones. The milestone
notes and reports in `notes/` describe each run, and each macro in `paper/numbers.tex` names the file it comes from.
Cached keys and large arrays are not in the repository; the pipeline recomputes them.

## Layout

```
PREREGISTRATION*.md   the three registrations, never edited
DEVIATIONS.md         every departure from them, dated, with its reason
configs/              models, relations and one YAML file per experiment
src/pkt/              facts and splits, models, key positions, keys, maps, patching, evaluation, metrics, probes,
                      statistics
scripts/              numbered pipeline steps (01-12) and the drivers of each milestone and follow-up
                      (m1x_, m2_, m2x_, m3_, m3x_), plus the paper's number script
tests/                unit tests, written before the code they test
results/<run_id>/     one folder per run: config.yaml, meta.json (git commit, packages, seed, device, timing) and
                      outputs as JSON, CSV or parquet
notes/                milestone notes and reports, and the specifications of the exploratory analyses
paper/                LaTeX sources, figure data, figures, tables and the paper PDF
toy/                  numpy toy models
```

## Conventions

- Layer ℓ is the output of decoder block ℓ (0-indexed), read with a forward hook on `model.model.layers[ℓ]` and
  written with the same hook. `output_hidden_states` is not used (its last entry is post-norm in many models).
- The key is that hidden state at the last token whose character span overlaps the subject (fast-tokenizer
  offsets), computed after tokenization and again after left padding.
- Patching happens during the prefill pass only; the hook removes itself after one call, and decoding is greedy.
- The map is orthogonal Procrustes with one global scale, fitted in closed form on training facts that both models
  recall. Splits are by subject. Map A, introduced after Milestone 2 and registered for Milestone 3, leaves out of
  the fit every training fact whose key norm, on either side, exceeds five times the median norm at that layer.
- Models run in bfloat16; keys are cached as float16; all linear algebra is in float64 or float32.

## Use of AI

This work used Claude (Anthropic), a large language model, throughout. It helped design the experiments and draft
the three registrations, and as a coding agent (Claude Code) it helped run the analysis code on rented GPUs under the
author's instructions. `CLAUDE.md` holds the working instructions it followed. The author reviewed and approved every
hypothesis, registration and analysis decision, and takes full responsibility for the content. Every number in the
paper is generated by script from saved runs.

## License

The code is released under the MIT License (`LICENSE`). The LaTeX style and bibliography-style files in `paper/`
(`*.sty`, `*.bst`) keep their own licenses.

## Citation

```bibtex
@misc{donneys2026readlate,
  author       = {Donneys, Juan Diego},
  title        = {Read Late, Write Early: Why Geometric Similarity Misses Where One {LLM} Can Use Another's
                  Representations},
  year         = {2026},
  howpublished = {\url{https://github.com/JuanDiegoDC/platos_key}}
}
```

This work builds on Plato's Key; please cite it too:

```bibtex
@misc{cheng2026platoskey,
  author        = {Cheng, Vivien and Liu, Jerry and Sul, Stuart H. and Baig, Yasa and Yau, Morris and R{\'e}, Christopher},
  title         = {{Plato's Key}: The Shared Geometry of Language Models},
  year          = {2026},
  eprint        = {2612.33762},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}
```
