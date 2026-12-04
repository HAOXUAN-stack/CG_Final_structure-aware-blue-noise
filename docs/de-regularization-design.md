# Design note: variational de-regularity (L2)

Status: **D1 implemented** (`DistanceEntropy` in `src/saot.py`, methods `dr` / `dr_full`).
λ_d = 32 chosen by uniform-density pilot: cv_nn +23% vs BNOT at <0.6% capacity RMS
(λ = 128 starts to damage capacity). See the `dereg` sweep in `run_sweep.py` and the
uniform spectral experiment for validation data.

## Problem

The proposal's second claimed contribution (L2) is a *variational* replacement for
BNOT's heuristic de-regularity (jitter + 1% injected defects, Sec. 4.6 of [1]).
In the current formulation both new regularizers depend on the density field:

- `R_aniso` is weighted by coherence, which is zero on constant density;
- `R_edge` is weighted by `|grad rho|`, which is zero on constant density.

So on a constant density field SAOT-Full reduces exactly to BNOT-Raster and
inherits BNOT's lattice-like regularity; the paper's point sets show visible
artifacts that the authors fix heuristically. Our README and the report state
this limitation explicitly.

## Requirement

A regularizer `R_dr(x)` such that:

1. It is **active on constant density** (non-vanishing gradient at rho = const).
2. It is **differentiable** (inside the variational formulation, unlike jitter).
3. It **fights lattice order, not uniformity**: capacity constraints already
   enforce global uniformity; the term should only penalize *crystalline*
   configurations (near-regular lattices), leaving genuinely disordered
   blue-noise states alone.
4. It does not break the W-step: it regularizes positions only, so the
   capacity-constrained weight solve remains untouched (same design decision
   as R_aniso / R_edge).

## Candidate designs

### D1 — Pair-distance distribution entropy (recommended first try)

Let `d_i` be the distance from sample i to its nearest neighbor and define a
soft histogram over distances with Gaussian kernels centered at `m` bins on
`[0, d_max]`:

    q_k(x) = (1/Z) sum_i exp( -(d_i - mu_k)^2 / (2 sigma^2) ),   Z = sum_k q_k
    H_d(x) = -sum_k q_k log q_k / log m

De-regularizer: `R_dr = -lambda * H_d(x)` (minimize -> maximize the entropy of
the NN-distance distribution).

- Lattice states concentrate `d_i` on one value -> low `H_d` -> penalized.
- Disordered blue noise has a broad NN-distance distribution -> high `H_d`.
- Fully differentiable (`d_i` through cKDTree or a soft k-NN selection that
  changes slowly enough for a fixed-diagram substep).
- Active on constant density. Cost: O(n log n) + soft histogram; cheap.

Risk: maximizing distance entropy could slightly inflate `normalized_min_distance`
(the good blue-noise metric moves the same direction), but the paired metrics
already track this, so it is measurable rather than dangerous.

### D2 — Spectral peak penalty

Measure the height of the highest radial power-spectrum peak at intermediate
frequencies (the "lattice ring" that BNOT's de-regularity removes) and add
`R_dr = lambda * peak_height`. Differentiable in principle, but each evaluation
requires an FFT of a splatted point field; gradient through splat weights is
messy. Keep as fallback if D1 underperforms.

### D3 — Orientational order parameter

The standard `psi_6` hexatic order parameter from colloidal physics: lattice
neighborhoods have |psi_6| near 1, disordered ones near 0. Penalize
`R_dr = lambda * mean |psi_6|`. Differentiable, cheap (k-NN based), and has a
clean physics narrative. Pair with D1: D1 controls distance spread, D3 controls
angular order.

## Evaluation plan

- Uniform density, 256 points, seeds 0-4 (reuse `run_uniform_task`):
  compare BNOT-Raster vs BNOT-Raster + R_dr on
  `spectral_anisotropy_8_24`, `low_frequency_power_1_5`,
  `normalized_min_distance`, `cv_nn_distance`.
- Qualitative: point sets and periodograms side by side (lattice ring should
  flatten without destroying the blue-noise plateau).
- Structure images: verify no regression on alignment / SSIM / capacity.

## Integration

- New Config fields: `lambda_dereg`, `dereg_bins`, `dereg_bandwidth`.
- New method labels: `dr` (BNOT + R_dr) and `dr_full` (BNOT + R_dr + A + E).
- Keep `soft_entropy=True` default for any rerun so the edge ablation stays
  meaningful.
