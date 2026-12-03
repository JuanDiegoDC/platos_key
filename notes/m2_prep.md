# Milestone 2 preparation (3 December 2026)

Registration 2 filed on OSF on 3 December 2026 (https://osf.io/vw5d4, embargoed), committed as `PREREGISTRATION_2.md`
(commit 5bd8420). Nothing was run on the four Milestone 2 models (only their `config.json` files were fetched for the
projection: layer counts and widths). Everything run in this block is on Milestone 1 pairs and is **exploratory under
both registrations**; all of it is under `results/m1_exploratory/`.

## 1. What was built

- `CLAUDE.md`: Milestone 2 follows Registration 2 (12 directed pairs, full-depth grid, Gate 1b, included pairs,
  90% peak region, P5, P1–P4 thresholds); both OSF links; probe wording corrected to the registrations (one probe
  per model and layer). `README.md`: both OSF links.
- `pkt.maps`: Procrustes SVD in the span of the training facts (`SpanFactor`, `fit_procrustes_factored`; torch
  float64, GPU or CPU). One complete QR per (model, layer), reused across grid cells; each cell then needs an n x n
  SVD (CPU, keeps the gesvd fallback) and one d_B x d_A product (GPU). `method="reference"` keeps the Milestone 1
  numpy path; `configs/m1_sweep.yaml` pins it so Milestone 1 reruns reproduce. Seeded random completions
  (diagnostic only). Restricted swaps (`restrict_to_subspace`, `subspace_variance_share`).
- `scripts/04_sweep.py`: per-axis max depth (`max_depth_A/B`, `--max-depth-A/B`; 1.0 = full depth), per-fact
  validation outcomes for every cell (`val_outcomes.parquet`, `val_pairs.parquet`; resume checks they agree with
  `val_grid.parquet`), per-cell map/swap timing, the next cell's map fitted in a worker thread while the GPU
  evaluates the current one, Registration 2 per-pair criteria in `summary.json` (Registration 1's `gate1` only when
  the config has a depth window).
- `pkt.surfaces`: peak-region centroid, surface from per-fact outcomes, P5 Δ with a joint bootstrap over validation
  facts, P5 decision, per-model role depths. `pkt.evaluate`: `replication_criteria`, `gate1b_outcome` (refuses an
  incomplete set of 12), `included_pairs`.
- `pkt.metrics`: mutual kNN, linear CKA, Procrustes similarity/distance, key versions (raw, z-score, centered,
  top-m PCs removed), covariance spectra, spectral mismatch, per-layer factors for grid sweeps.
- `pkt.probes`: dual-form ridge answer probe, top-1 among the relation's candidates, α selection, probe basis.
- `pkt.decisions`: P1–P4 decision rules; median-pair bootstrap CI for P3.
- `pkt.pipeline`: shared splits/maps/probe data for steps 06–11.
- Scripts: `03b_unembed.py`, `06_p1_profiles.py`, `07_p2_predictors.py`, `08_p3_tail.py`, `09_p4_rotation.py`,
  `10_p5_peaks.py`, `11_decisions.py`; rehearsal drivers `m1x_run_sweeps.sh`, `m1x_run_analyses.sh`; checks
  `m2prep_procrustes_check.py`, `m2prep_completion_spread.py`; `m2prep_projection.py`.
- Tests written before the code for each piece: `test_procrustes_fast.py`, `test_surfaces.py`, `test_metrics.py`,
  `test_probes.py`, `test_decisions.py`, additions to `test_stats.py`.
- `DEVIATIONS.md` (2026-12-03): implementation choices for P1–P5 that Registration 2 leaves open, fixed before any
  Milestone 2 data, for the human's review.

## 2. Procrustes speed-up: the acceptance check failed (decision needed)

Requested: the fast rotation must match numpy on random matrices and on cached Milestone 1 keys, and transfer on a
few Milestone 1 cells must not change beyond the noise floor.

- **Matrices: pass.** Where the rotation is identified it matches numpy: entry by entry when n_train ≥ min(d_A, d_B);
  on the training span when n_train < min(d_A, d_B) (mapped training keys agree to ~4e-13; same Procrustes
  objective; semi-orthogonal). Checked on random matrices and on three cached Milestone 1 cells, on CPU and GPU
  (`tests/test_procrustes_fast.py`).
- **Transfer: fail.** `results/m1_exploratory/procrustes_check/` (9 cells, 3 pairs, validation pairs): reference
  (numpy) vs fast flips a mean 3.2% (max 5.6%) of per-fact outcomes, against a batch-size noise floor of mean 0.7%
  (max 2.3%). Largest accuracy change 3.7 points (llama→qwen, M1-selected cell 18/9: 30.7% → 27.0%); the other
  eight cells move ≤ 1.1 points. The reference rerun reproduces every stored Milestone 1 value exactly.
- **Why.** With n_train (525–747) below the key widths, the rotation is not determined off the span of the training
  keys; numpy (LAPACK gesdd) fills that part with an arbitrary isometry, and so does the fast path, differently.
  `results/m1_exploratory/procrustes_completion_spread/`: three seeded random completions (each an equally valid
  Procrustes solution) flip 3.6% of outcomes against each other and 3.4% against numpy — the same size as
  reference vs fast (3.2%). Accuracy range over the five completions per cell: mean 1.8, max 4.2 points. The
  spread is largest when the recipient is narrower than the donor (llama→qwen: the completion also decides which
  out-of-span donor directions are dropped). At llama→qwen's M1-selected cell the numpy completion gives 30.7% and
  the four others 26.5–28.8%: a selection effect (the cell was chosen on numpy's completion).
- **Consequence.** The full-rotation estimator has a completion component that Registration 2's sentence "neither
  changes any estimate" does not anticipate. Milestone 1 numbers are reproducible only with the same LAPACK build.
  The same holds for GPU vs CPU QR in the fast path (step 07 picked RPA cell (8, 12) on CPU and (9, 13) on GPU for
  qwen→llama; ρ 0.557 vs 0.561).
- **Options for Milestone 2 (the human's decision; recorded in DEVIATIONS.md once decided, before any M2 run):**
  1. *Fast path, deterministic completion, with a deviation entry* (recommended): document that the completion is
     arbitrary in every implementation, and report a completion-sensitivity band at each selected cell (test
     transfer under ~5 seeded completions). ~10× faster.
  2. *numpy reference path*: same estimator family, numpy's arbitrary completion; per-cell 10 s at M1 widths and
     ~30 s at M2 widths (n = 1,500, d = 3,584–4,096), i.e. ≥ 53 CPU-hours for 6,384 cells unless parallelised.
  3. *Span-restricted map as primary* (identified, no completion): a larger deviation from the registered
     estimator; in Milestone 1 it was within 2 points of the full rotation.
- Speed (this machine): map per cell 0.7–1.0 s at M1 sizes vs 8–11 s for the reference; ~3 s at n = 1,500 and
  ~7.7 s at n = 2,500 for M2 widths (synthetic), dominated by the n x n CPU SVD, overlapped with GPU generation.
  Step 04 for qwen→llama: 312 s vs 3,310 s in Milestone 1.

## 3. Dress rehearsal (EXPLORATORY under Registrations 1 and 2)

Four Milestone 1 pairs that meet Registration 2's inclusion rule (per-pair criteria on the M1 numbers, ≥ 200 test
facts): qwen→llama, granite→llama, llama→qwen, llama→granite. Fast Procrustes path. Donor grid at full depth for
the two Llama-donor pairs (`--max-depth-A 1.0`); recipient grids and the other two pairs keep the M1 70% grid, so
peak centroids on those axes are computed on a truncated grid. Full tables: `results/m1_exploratory/decisions/decisions.md`
(run `results/m1_exploratory/decisions`; inputs `sweep/`, `p1/`–`p5/`).

- Step 04 reruns: all four pairs meet the per-pair criteria (test transfer 30.4–41.1%, best control ≤ 1.9%).
  llama→qwen now selects donor layer 21 (depth 0.79), beyond the old 70% grid; llama→granite stays at 18 (0.68).
  Noise floor 0.0–1.4%.
- Rehearsal outcomes against Registration 2 thresholds (4 pilot pairs; not tests of anything): P1 not met (peak
  distance shrinks 0.20 but ρ rises only 0.07); P2 not met (median ρ_RPA 0.56; RPA-selected cells transfer worse,
  e.g. granite→llama 3.7% vs 36.3%); P3 not met and reversed (PCA-restricted beats probe-restricted; median-pair
  difference at k = 32: −5.2 points [−7.7, −2.6]); P4 not met (ρ = 0.20, n = 4); P5 met (Δ = +0.15 to +0.48, all
  CIs above 0, median 0.32).
- Pipeline issues found and fixed during the rehearsal:
  - P3's probe basis has rank ≤ (distinct training answers − 1); its rank was 187 (qwen recipient) and 152 (granite recipient), 340 for llama;
    all below k = 256 where < 256. k above the rank is now recorded as undefined (the decision uses k ≤ 64). For Milestone 2 the
    rank should exceed 64 comfortably, but k = 128/256 may be undefined for some recipients.
  - First-token collisions: Granite's 49k vocabulary splits common answers (" Paris" → "ĠPar" + "is"); 56% of its
    facts share a first token with another answer of the same relation (Qwen and Llama: 18%). Mistral-7B-v0.3 has
    a 32k vocabulary, so its probe (P2, P3) will be coarser; worth knowing before Milestone 2.
  - Unthrottled OpenBLAS (64 threads) made steps 06–07 crawl next to other jobs; all drivers set 16 threads.

## 4. Time and GPU use

Measured (L40S; `results/m1_exploratory/gpu_time.log` and each run's `meta.json`):

| step | seconds |
|---|---|
| Procrustes transfer check (9 cells x 3 evaluations) | 459 |
| completion-spread diagnostic | 601 |
| 04 sweeps (qwen→llama 361 cells / granite→llama 266 / llama→qwen 532 / llama→granite 392) | 312 / 492* / 465 / 497 |
| 06 P1 per pair | 89–108 |
| 07 P2 per pair (probes ~200 s on CPU, RPA surface ~190 s) | 394–434 |
| 08 P3 per pair (12 restricted swaps) | 17–43 |
| 09 P4 per pair (6 swaps + spectra) | 28–46 |
| 10 P5 per pair | 2 |
| **total this block, incl. ~60 s smoke tests and one failed 08 (18 s)** | **≈ 5,310 s ≈ 1.5 h** (budget 4 h) |

\* granite→llama ran next to a CPU-heavy check (swap 1.4 s/cell instead of ~0.8); excluded from the projection anchor.
Per cell at M1 sizes: swap 0.6–1.1 s (215–261 validation pairs), map 0.1–0.5 s, hidden behind the swap.

**Projection for Milestone 2** (`scripts/m2prep_projection.py` → `results/m1_exploratory/projection/projection.json`;
an ESTIMATE: no M2 model has been run). 6,384 cells over 12 pairs (grids 28/16/21/28). Swap time scaled from the
Llama-3.2-3B recipient (3.2B) to 7.2–9.2B models, with no scaling as a low end and linear-in-parameters as a high
end; validation pairs per pair unknown until recall (assumed 250 / 400 / 600):

| validation pairs | no scaling | linear in parameters |
|---|---|---|
| 250 | 3.5 h | 8.7 h |
| 400 | 5.6 h | 13.8 h |
| 600 | 8.4 h | 20.8 h |

Floor from the CPU map (overlapped, so it binds only when longer than the swap): 6,384 x ~3 s ≈ 5.3 h at
n_train ≈ 1,500, ≈ 13.7 h at n_train ≈ 2,500. Gemma-2-9B runs eager attention (slower). Not included: downloads
(~65 GB), steps 02/03/03b for four models (Milestone 1: ~1–5 min per model per step), the noise-floor batch-1
passes at 7–9B. Planning figure: **about 10–20 GPU-hours** for Milestone 2 under option 1, more under option 2.

## 5. Run IDs

- `results/m1_exploratory/procrustes_check/`, `results/m1_exploratory/procrustes_completion_spread/`
- `results/m1_exploratory/unembed/<model>/` (+ `cache/unembed/<model>.npz`, gitignored)
- `results/m1_exploratory/sweep/<pair>/` (step 04, per-fact validation outcomes)
- `results/m1_exploratory/p1/ … p5/<pair>/`, `results/m1_exploratory/decisions/`
- `results/m1_exploratory/projection/projection.json`

## 6. Known issues / open questions for the human

1. Procrustes completion (Section 2): choose option 1, 2 or 3 before Milestone 2.
2. Review the DEVIATIONS.md entry of 2026-12-03 (implementation choices for P1–P5).
3. P3 at k = 128/256 may be undefined for recipients with few distinct training answers; P2/P3 probes are coarse
   for small-vocabulary tokenizers (Mistral).
4. P5's centroid depends on grid coverage; Milestone 2 uses full depth on both axes, so this rehearsal's truncated
   recipient grid does not carry over.
5. `configs/m2_recall.yaml` / `m2_keys.yaml` are not written yet (trivial copies with new out roots).
