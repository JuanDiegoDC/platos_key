# Deviations from PREREGISTRATION.md

Each entry: date, what changed, why, and which analyses it affects. Entries are
appended before the affected analysis is run. The pre-registration itself is
never edited.

## 2026-11-30 — Gate 1 threshold clarification: transfer must be above zero

**What.** The Gate 1 criterion "test transfer is at least 10× the best control" is evaluated as
`transfer > 0 and transfer >= 10 * best_control`. The pre-registered wording is kept; the added clause only
rules out the degenerate case where transfer and every control are exactly zero, which the literal inequality
`0 >= 10 * 0` would pass.

**Why.** Found in an end-to-end smoke test on a random tiny model (all accuracies zero), where the literal
inequality reported the criterion as satisfied. No real data existed when this was recorded.

**Affects.** Gate 1 (H0) only. No other threshold changes.

## 2026-11-30 — Added exploratory analysis: span-restricted Procrustes

**What.** Alongside the primary, pre-registered Procrustes map (full rotation R = U Vᵀ from the SVD of
Z_Bᵀ Z_A, one global scale), step 4 also reports a span-restricted variant at the selected layer pair:
singular directions whose singular value is below numpy's default rank tolerance
(σ_max · max(d_A, d_B) · ε_float64; the tolerance and the retained rank are saved with the run) are dropped,
so R_r = U_r V_rᵀ, and the mapped key is μ_B + s · R_r (z_A − μ_A). Components of a test key outside the
training span therefore map to the recipient's training mean. The scale s is the same as in the primary map.

**Why.** When n_train < min(d_A, d_B) the full rotation is not unique on the orthogonal complement of the
training span (the SVD returns an arbitrary completion). Milestone 1 pairs are expected to be in this regime
(about 1,000–2,500 shared training facts against widths of 1,536–3,072). The variant measures how much of the
primary result depends on that arbitrary completion.

**Affects.** Nothing pre-registered. The primary result, layer selection and Gate 1 use the full rotation.
The variant is labelled exploratory and reported next to the primary number for every pair.
