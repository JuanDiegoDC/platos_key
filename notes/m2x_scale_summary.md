## Summary

Block G tests whether a few very large keys distort the scale of the map. Two variants of the span-restricted map were swept on all 12 pairs: **A** drops training keys above 5× the layer's median norm (either side) from the mean, rotation and scale; **B** keeps the usual mean and rotation and replaces the Frobenius scale with the ratio of median centered norms.

**Main results**

- **Transfer into Qwen recovers, mostly under A.** All three pairs into Qwen fail the per-pair criteria under the primary and span-restricted maps and all three meet them under A; two of three meet them under B.

  | pair | primary | span-restricted | A | B | half the self-swap |
  |---|---|---|---|---|---|
  | mistral→qwen | 6.1 | 10.4 | 32.0 | 21.9 | 18.5 |
  | gemma→qwen | 13.9 | 15.7 | 36.0 | 22.1 (fails) | 23.0 |
  | falcon→qwen | 11.4 | 12.9 | 26.2 | 21.0 | 20.0 |

  Test transfer in %, each at that map's own validation-selected cell.
- **Hypothesis 1 (mapped keys arrive too large) is supported.** At A's selected cells the span-restricted map delivers keys 7 to 14 times the median norm of an ordinary Qwen key; A delivers 0.91 to 0.92 times (section 4a).
- **B recovers less because it keeps the contaminated recipient mean.** Under B the mapped keys still arrive 1.6 to 2.2 times too large, and the recipient mean alone is 1.4 to 1.8 times the median key norm (against 0.6 under A).
- **Pairs meeting the criteria:** 9 of 12 under the primary and span-restricted maps, **12 of 12 under A, 11 of 12 under B** (gemma→qwen fails the self-swap criterion under B: 22.1 against 23.0).
- **Hypothesis 2 (late donor peaks are partly the artifact) is supported in part.**
  - Qwen's mean donor peak moves from 0.97 (span-restricted) to 0.77 under A and 0.90 under B.
  - Falcon's moves from 0.91 to 0.84 under both.
  - Mistral (0.65 → 0.70 / 0.69) and Gemma (0.70 → 0.73 / 0.71) barely move, so Qwen and Falcon still peak later as donors than the other two.
- **P5 keeps its form under both variants.** Median Δ is +0.40 over 12 pairs under A and +0.45 over 11 pairs under B (primary +0.51, span-restricted +0.46, 9 pairs each); Δ > 0 in every pair meeting the criteria.
- **Other pairs also gain under A.** Every pair is at or above its span-restricted value; the largest gains outside Qwen as recipient are qwen→mistral (24.5 → 32.7), mistral→falcon (29.2 → 36.4) and qwen→gemma (27.7 → 33.7). mistral→gemma and gemma→mistral are unchanged at their selected cells (no key excluded there).

**Step 1: position-0 facts**

- Qwen has 10 position-0 facts among the 1,698 it recalls (9 train, 0 validation, 1 test); Falcon has 16 of 1,647 (10 / 2 / 4); Mistral and Gemma have none.
- Each pair has at most 3 position-0 test facts on either side and none of them transfers under any of the four maps. Removing them changes test transfer by at most 0.4 points, so the damage comes through the fitted map (training keys), not through the test facts themselves.

**Symmetry, templates, selection test**

- Symmetry (section 5): the two directions' surfaces stay negatively correlated under both variants (c from −0.23 to −0.05 under A, −0.25 to −0.01 under B; span-restricted −0.34 to −0.13), and their peaks stay 0.43 to 0.65 (A) and 0.42 to 0.67 (B) apart.
- Templates (section 6): the depth templates fit the variant surfaces as well as before. Median ρ leaving one pair out is 0.91 under A and 0.85 under B (0.89 on the span-restricted surfaces); leaving one model out, 0.89 to 0.92 under A and 0.82 to 0.89 under B.
- Selection test (section 7): under A the rank-1 template with one model held out gives a median test transfer of 31.1 against 34.0 at the validation-selected cell, within 5 points in 8 (donor's model held out) and 9 (recipient's model held out) of 12 pairs. Under B it gives 26.4 and 28.1 against 32.0, within 5 points in 4 of 11 pairs each way; the pairs into Qwen do worst.

**Things that differ from what was expected or planned**

- **Gemma also has keys above the 5× threshold**, at a few mid-depth layers (up to 20 training keys in the mistral↔gemma pairs, 64 of 336 grid cells). Block F reported none for Gemma. No key is excluded at the selected cells of mistral↔gemma, so those two pairs are identical to the span-restricted map there.
- **qwen→falcon under A selects donor layer 9** (depth 0.36) where the other maps select 19 to 26; its peak-region centroid is at 0.67, so the surface has a broad early region under A.
- **Validation grids used stacked batches.** Both variants were evaluated in one generate call per standard batch, to fit the cap. On 56 cells run both ways, 6 of 12,500 (A) and 8 of 14,000 (B) per-fact outcomes differ. Test numbers and controls use the standard batch of 64. Re-running each selected cell with the standard batch gave identical per-fact outcomes in 14 of 24 cases, lowest agreement 98.5%.
- **Cells where A excludes no key were copied from the Block F span sweep** (A is the span-restricted map there); counts per pair are in section 2–3.
- **One sweep crashed and was resumed.** qwen→falcon ran out of GPU memory while sharing the GPU with a pair into Gemma; it was restarted with `--resume`, and the two remaining pairs into Gemma were run alone (`scripts/m2x_scale_run_sweeps2.sh`).
- **Recorded commits.** The first six sweeps record commit 5a0b077 (clean). The last six and the selection test record 0483c61 with a dirty flag: the tracked files that differed were result files rewritten by a dry run of the CPU analyses, not code.
- The RPA column in the template summary is n/a for A and B because RPA was saved only for the nine Milestone 2 included pairs.
- GPU: NVIDIA L40S; torch 2.15.0, transformers 5.24.1 (full versions in each run's meta.json). GPU wall-clock time was 4.0 h of the 6 h cap (last section).
