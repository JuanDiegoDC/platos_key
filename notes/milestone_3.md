# Milestone 3 (Registration 3, https://osf.io/d37us; text: PREREGISTRATION_3.md, commit c654c01)

Block H, final version.

## Template T (frozen 2026-12-06, before any Milestone 3 model, tokenizer or computation)

- Run: `results/m3_template/` (code commit 6ccf243; script `scripts/m3_template.py`, functions `pkt.m3.build_template`
  = the Block F step 1d functions of `pkt.m2x`; copies of the code as run are in `results/m3_template/code/`).
- Input: the 12 Milestone 2 validation transfer surfaces under map A
  (`results/m2x/scale/A_outlier_excluded/<pair>/val_grid.parquet`, commit 53f163a; file hashes in `template.json`).
- Construction (Registration 3, Section 4): each surface divided by its maximum; averaged within a 10 × 10 grid of
  depth bins of width 0.1 (donor × recipient); mean over the 12 pairs; best rank-1 approximation with nonnegative
  signs; evaluated on a new pair's grid by bilinear interpolation between bin centres (0.05 to 0.95), constant
  beyond the outer centres.
- **T sha256: `94a2a4c7c56ce1088cd678b57a01639c559fdd3bb139a09abc683ff4aa28e8fa`** (the 100 values of T as
  little-endian float64 in C order, donor bin major; `pkt.m3.template_sha256`). The file `template_T.npy` and its
  own sha256 are recorded in `template.json`.
- In-sample check (T was fitted on these surfaces): Spearman ρ between T and each Milestone 2 surface has a median
  of 0.923 (0.889 to 0.965); per pair in `results/m3_template/in_sample.md`.

## Outcome (2026-12-06)

Gate 1c passed (12 of 12 pairs under map A; all 12 included), so H1–H5 are confirmatory. H1, H2, H3, H4 supported; H5 not supported ((a) fails for OLMo-2, (b) met, (c) untestable). Full tables: `notes/m3_report.md`, `results/m3_decisions/decisions.md`.

## Run IDs (directory under `results/`, code commit in its `meta.json`)

| run | commit | what |
|---|---|---|
| `m3_template` | 6ccf243 | template T |
| `m3_start_tokens` | e58d894 | start-token table |
| `m3_identity/<model>` | 7cfec9e | identity-patch check |
| `m3_recall/<model>`, `m3_recall/pair_counts.*` | 7e5dbb0 | steps 02, 02b |
| `m3_keys/<model>` | 7e5dbb0 | step 03 (arrays in `cache/`, gitignored) |
| `m3_position0` | 4d84421 | position-0 counts and norm ratios |
| `m3_sweep/{A_outlier_excluded,F_span_frobenius}/<pair>` | c60de19 | step 04, 12 pairs |
| `m3_gate1c` | c60de19 | Gate 1c, evaluated once |
| `m3_similarity/<pair>` | 1941a36 | mutual kNN and CKA surfaces, raw and z-scored |
| `m3_decisions` | 1941a36 | H1–H5 |
| `m3_logs` | – | step logs, `gpu_time.log` |

GPU: NVIDIA L40S (46 GB); torch 2.15.0+cu132, transformers 5.24.1. GPU time 3.28 h of the 10 h cap (sweeps 3.09 h). Projection after two sweeps: about 3 h for 12, under the cap.

## Start tokens

| model | adds a start token | expected in Registration 3 | position-0 facts train / val / test |
|---|---|---|---|
| Llama-3.1-8B | yes (`<|begin_of_text|>`) | yes | 0 / 0 / 0 |
| OLMo-2-1124-7B | no | no | 8 / 0 / 2 |
| deepseek-llm-7b-base | no | yes (differs) | 3 / 0 / 0 |
| Qwen3-8B-Base | no | no | 10 / 0 / 1 |

## Design choices

- `scripts/m3_sweep.py` does one pair end to end: self-swap, validation grid for maps A and F (a cell is run once when A drops no fact), each map's selected cell on test, map A's controls (5 random maps, shuffled, recipient mean, no swap), batch-1 noise floor, the seeded-completion map at A's cell, and the template cell. Stop rules are exit codes (3: random control ≥ 3%; 4: self-swap < 10% everywhere); neither fired.
- Map A = `VariantFitter("A")` (facts with a key norm above 5× the layer median on either side dropped from the fit); map F = same fit with no fact dropped.
- Shuffled control: donor rows permuted within map A's kept facts, keeping A's means and scale.
- Template cell: argmax of T interpolated on the pair's grid; ties to the lower donor layer, then the lower recipient layer.
- All attention implementations are the default (identity-patch check passes for all four).
- Everything else as in DEVIATIONS.md (three entries dated 2026-12-06).

## Known issues

See section 8 of `notes/m3_report.md` (flags): DeepSeek start token and decoder, OLMo-2's small position-0 keys, four pairs under 1,500 shared facts, the 3.0% noise floor of Llama→Qwen3, `dirty: true` in three early `meta.json` files, deleted Milestone 2 weights.
