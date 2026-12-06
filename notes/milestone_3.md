# Milestone 3 (Registration 3, https://osf.io/d37us; text: PREREGISTRATION_3.md, commit c654c01)

Block H. This file is filled in as the block proceeds; the final version is written at step 9.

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
