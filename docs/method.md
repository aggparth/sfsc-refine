# Method

The SFSC refiner aligns subtomograms by gradient ascent on the spectral signal-to-noise-ratio-based Fourier shell correlation
(SFSC) of Singla et al. (2021). Singla et al. introduced the SFSC as a score for ranking aligned subtomogram clusters; here
the same quantity, summed over the low-frequency shells, is the objective that the particles' poses are optimised for. Each
particle i has a rotation R_i ∈ SO(3) and a shift τ_i ∈ R³; the two halves of a data set are aligned separately.

The code is in `src/sfsc_refine/objective/core.py` (used by `gpu.py`, every particle on the GPU, and `stream.py`, the same numbers
with particles streamed through the GPU),
`optimise/passes.py` and `k_selection/`. The module docstrings hold the full detail; this page is the overview.

```mermaid
flowchart LR
    P["particles and wedge<br/>(one half)"] --> S["start poses<br/>(stored, identity, EMAN2 or RELION)"]
    S --> K0["starting K<br/>(FSC 0.143 shell)"]
    K0 --> O["gradient ascent on SFSC<br/>shells 1..K, rotations + shifts"]
    O -->|"every 5 accepted steps"| DK["Dynamic K:<br/>RELION FSC at current poses,<br/>K ← max(K, K_new)"]
    DK --> O
    O -->|"pass ends"| RC["re-centre particles<br/>by whole voxels"]
    RC -->|"up to 3 passes"| O
    RC --> F["final poses<br/>→ RELION-built gold-standard FSC"]
```

## 1. Objective

For one half, with u_i the particle multiplied by a soft sphere (radius 0.9 · D/2, raised-cosine edge of 4 voxels), rotated by
R_i, multiplied by the sphere again, Fourier transformed to F_i and phase-shifted by τ_i, and with w_i(ξ) ∈ [0, 1] the
particle's wedge weight at pose R_i, the per-voxel sums are

    S(ξ) = Σ_i w_i F_i,     P(ξ) = Σ_i w_i |F_i|²,     M(ξ) = Σ_i w_i.

On the voxels with M ≥ 2 of shell r:

    A_r = Σ |S|² / M                      (signal)
    B_r = Σ (P − |S|² / M) / (M − 1)      (variance)
    η_r = A_r / B_r                       (spectral SNR)
    ζ_r = η_r / (2 + η_r)                 (the FSC this SNR implies between two half-sets)

and the objective is J = Σ_{r=1..K} ζ_r. These are Singla et al.'s definitions (Eqs. 4-9 of the paper, as in the original
implementation, sfsc_util_gpu.py), with soft weights w_i in place of binary masks; for w_i ∈ {0, 1} they are identical.

- **Rotation of a particle.** Fourier zero-padding onto a 2× grid (exact for a band-limited volume), then cubic B-spline
  sampling (`geometry.interp_rotation`, arm `os2o3`). Lower-order interpolation blurs each pose differently, which the
  objective would otherwise reward or penalise.
- **Wedge weights.** The analytic wedge W(R ξ) with a raised-cosine angular edge (`geometry.wedge_masks`, kind `soft`), so J
  is differentiable in R through the masks as well as through the particles.
- **Shells.** Shell 0 is excluded; K is chosen from the data (section 4).

## 2. Gradient

The gradient is exact (not finite differences) and computed on the GPU:

- **Rotations.** For a right perturbation R_i → R_i exp([w]×), dF_i/dw_k = FFT(S · ∇v · (e_k × o)), with v the rotated particle
  and S the sphere; ∇v is a spectral derivative, so nothing per particle is stored. It is the derivative of the band-limited
  rotated volume, not of the spline interpolant. The derivative of the soft wedge weights is included.
- **Shifts.** dF_i/dτ_a = −2πi ξ_a / D · F_i (no further FFT).
- **Shell factor.** dζ_r = 2 / (2 + η_r)² · (dA_r − η_r dB_r) / B_r, differentiated in full.
- **Gauge.** A common rotation or shift of all particles leaves J unchanged; the mean of the rotation gradients and of the
  shift gradients is removed.

## 3. Optimiser

Adam (Kingma & Ba 2015) on SO(3) × R³, in the manner of Riemannian adaptive methods (Bécigneul & Ganea 2019):

- **Rotations.** Moments ρ₁ = 0.91, ρ₂ = 0.95 (one second moment per body axis), ε = 1e-8; the update is R ← R exp(step), the
  first moment is parallel-transported along the step, and the mean step over particles is removed. First step size
  0.87/25 rad (2.0°).
- **Shifts.** A second Adam on R³ per particle, first step 0.5 voxel.
- **Acceptance.** One trial changes rotations and shifts together and is accepted only if J exceeds the best so far;
  otherwise both step sizes are halved. After an accepted step the step size doubles, up to its start value.
- **Stopping.** After 11 halvings, 20 consecutive rejections, when the last 10 accepted steps raised J by less than 1e-6 · |J|
  in all, or at the accepted-step ceiling (3000 per pass by default; a run that reaches it is flagged).
- **Passes.** After a pass, each particle is moved by the whole-voxel part of R_i τ_i, so that the box-centred sphere sits on
  the structure, and the next pass starts from the remainder; at most 3 passes (`optimise.passes`).
- **Checkpoints.** Every few accepted steps the poses, both Adams' moments and the step sizes are saved; a stopped run resumes
  from them (`optimise.checkpoint`).

## 4. Choosing K, the number of shells

Shells above the resolution the data support carry mostly noise; including them lets the optimiser fit noise. K is therefore
measured, not set:

- **Even/odd rule** (`k_selection.cutoff.k_of`): the FSC between the wedge-weighted averages of the half's even and odd
  particles at the start poses; K is the last shell before the first shell below 0.143 (at least 5).
- **Starting K between halves** (`k_selection.kratchet.gold_k0`): RELION's phase-randomised FSC between the two halves' maps at
  their start poses (each map built by `relion_reconstruct`, half 2 registered onto half 1, `relion_postprocess` with a soft
  sphere); K is RELION's last shell before the first fall below 0.143, converted to our box.
- **Dynamic K between halves** (`k_selection.kratchet.KRatchet`, rule `gold`): every 5 accepted steps the same FSC is measured at
  both halves' current poses (the two halves wait for each other and take turns on the GPU), and K ← max(K, K_new). K is
  measured again whenever the optimiser stops; a rise cancels the stop. K never falls. A half waiting for the other stops
  when the other has stopped (`k_selection.pair`: each half writes a heartbeat every minute; the limit is 15 minutes).
- **Fixed K**: the starting K for the whole run (`--dynamic-k-every=0`; the External job also takes a given K, `--k N`).

The RELION External job uses starting K between halves with Dynamic K between halves by default.

## 5. Starts

The objective is local: it refines poses near a good start. Starts used:

- the data's own stored alignment, or identity for unaligned data;
- the poses of one iteration of an EMAN2 or RELION refinement of the same half (`pipelines.real_data --start=eman2:N`
  or `--start=relion:N`, `pipelines.simulated --start=eman2|relion`); the iteration is chosen by a fixed rule on the program's own per-iteration half-map FSC
  and on how far each iteration's poses are from that program's final poses, with no use of true poses (`relion.iterations`);
- a coarse global search with constrained correlation (`pipelines.global_search`).

## 6. Evaluation

Every method's final poses are scored the same way: RELION builds both half maps from those poses for the same particles and
wedge volumes, and the gold-standard FSC with phase randomisation is read at its first 0.143 crossing (`relion.score`;
[conventions.md](conventions.md), Scores). On simulated data the poses are also compared with the true poses.

## 7. Not in this package

Point-group symmetry, soft (probabilistic) poses, per-particle noise terms and the earlier optimisers of the research code were
removed with the options that used them ([code_map.md](code_map.md)). The GPU objective's constructor refuses these settings.

## References

Singla et al. 2021; Kingma & Ba 2015; Bécigneul & Ganea 2019; Rosenthal & Henderson 2003; Scheres & Chen 2012; Chen et al.
2013. Full entries: [references.md](references.md).
