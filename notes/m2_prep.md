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
