# Conventions

Every convention below was fixed by a test on data with known rotations and shifts, not by reading documentation alone; the
module that holds each test or conversion is named.

## Arrays, boxes and centres

- Volumes are NumPy arrays indexed `[z, y, x]` (array axes 0, 1, 2), as `mrcfile` returns them.
- The optimiser's boxes are odd (91³, 61³, ...). The rotation centre is c = (D − 1)/2; in Fourier space, frequency 0 is at
  index D // 2 (`fftshift(fftn(ifftshift(v)))`), the same voxel.
- RELION and EMAN2 need even boxes. RELION's box is ours minus the last plane on each axis, or ours plus a zero plane when
  reading RELION's particles (`relion.score.to_odd`); EMAN2's simulated box is 90³ (ours clipped by the last plane). In every
  case the centre index is unchanged.

## Rotations

- **Pull convention.** A pose R acts on a volume as `out(o) = in(R (o − c) + c)` (`objective.shell_sfsc.rotate_volume`,
  `geometry.rotation.rotateTomominer`). `rotate(p_i, R_i)` puts particle i in the reference frame.
- **Masks.** A particle rotated by R has Fourier transform F(R ξ), so its wedge mask is W(R ξ) (`geometry.wedge_masks`).
- **Updates.** Poses change by right multiplication, R ← R exp([w]×), with w a body-frame 3-vector in radians;
  `exp([w]×)` equals `scipy.spatial.transform.Rotation.from_rotvec(w).as_matrix()` (`optimise.so3`).
- **Gauge.** A common right rotation of all particles, and a common shift, leave the SFSC unchanged. The optimiser removes the
  mean of the rotation and shift gradients (`gauge_project`); two independently aligned halves can therefore end in different
  global frames, and are registered (rotation and shift, `fsc.register.register_rigid`) before their FSC is taken.

## Shifts

- τ_i is in voxels along the reference-frame array axes. A particle with pose R and shift τ sits at `rot(P, R)(x − τ)` in the
  reference frame; in the objective, τ_i enters as the phase ramp exp(−2πi ξ·τ_i / D) on the transform of the rotated particle.
- A raw shift d = R τ (content moved by +d, `f(x − d)`) undoes a reference-frame shift τ (`optimise.trans_align.shift_volumes`).
  Between passes the particles are re-centred by the whole-voxel part of d (`optimise.passes`).
- Shifts are reported relative to the particles as stored, and the mean shift of a half is removed before scoring (a common
  shift only moves the map).

## Missing wedge

`W(ξ) = [atan2(|ξ₀|, |ξ₂|) ≤ α]` (and |ξ| below the box radius) in centred index coordinates: W = 1 on the measured region,
the beam is array axis 0 and the tilt axis array axis 1. α is the maximum tilt angle: 60° for the simulated and ribosome sets,
66° for GroEL and 43.5° for apoferritin. The analytic wedge reproduces the simulated sets' mask file with no mismatched voxel
(`geometry.wedge_masks.self_test`). The objective uses soft weights (a raised-cosine edge across the boundary), which equal the
binary mask for weights in {0, 1} and make the objective differentiable in the pose through the mask as well.

## Halves

Half A is the particles at even positions, half B at odd positions, within each protein (simulated) or set (real). The halves
are aligned separately and never share data (gold standard, Scheres & Chen 2012). In RELION files, `rlnRandomSubset` 1 is A
and 2 is B.

## Fourier shells and resolution

- The SFSC objective uses the shells r with |ρ − r| ≤ 0.5 (ρ the voxel's radius); shell 0, the single zero-frequency voxel, is
  never used. K is the number of shells used: the objective sums shells 1 to K.
- FSC curves use shells by rounded radius, 0 to D // 2.
- Resolution at shell s is D · a / s Å for a box D at a Å per voxel (364 / s Å for the simulated 91³ box at the assumed 4 Å).
- Every resolution is read at the **first** crossing of 0.143 (Rosenthal & Henderson 2003), not the last.

## RELION

- **Angles.** RELION's matrix A(rot, tilt, psi) = P R P for our pose R, with P the reversal of the array axes
  (`relion.baseline.relion_matrix`, `relion_angles`).
- **Origins.** `(rlnOriginX, Y, Z)Angst = −(d₂, d₁, d₀) · a` for content moved by +d voxels along our array axes; so
  τ = Rᵀ (Z, Y, X) / a in our reference frame (`relion.baseline.ours_from_relion`).
- **Frames.** Real sets stored in a pre-aligned frame Q (the set's `start_R.npy`) are given to RELION as R_frame = Qᵀ R; for the
  simulated, unaligned and 1400-particle sets Q is the identity (`relion.score`, export).
- **RELION 5 pseudo-subtomograms.** The data and weight volumes are in the subtomogram frame, and (rlnAngle*, rlnOrigin*Angst)
  relate them to the reference as for RELION 3 subtomograms, so the same converters apply; `rlnTomoSubtomogram*` angles are
  carried through (`io.relion5`).
- **Wedge.** On the simulated sets the wedge mask is given to RELION as the per-particle 3D CTF volume (`rlnCtfImage`).

## EMAN2

- **Rotation.** Our pose R = P Mᵀ P, with M the rotation of EMAN2's `xform.align3d` and P the axis reversal (EMAN2 indexes
  x, y, z). Checked on a noise-free map rotated by six known rotations (all within 1.6°) (`eman2.commands.poses_from`).
- **Shifts.** EMAN2's translation with the axes reversed and the signs kept (permutation [2, 1, 0], signs +), fixed in advance
  and independent of the true shifts (`optimise.trans_align.eman2_shifts`, frame "fixed").

## Scores

- **RELION-built FSC (the reported score).** Each method's poses are written as a RELION particle file for the same particles
  and wedge volumes; `relion_reconstruct --3d_rot --ctf` builds each half map; half B's map is registered onto half A's and the
  move folded into B's poses; `relion_postprocess` gives the gold-standard FSC with phase randomisation (Chen et al. 2013).
  Masks are the same for every method in a comparison: a soft sphere (radius 0.40 N, edge 0.08 N) and a molecular mask
  (`relion.score`).
- **Our wedge-compensated average** (`fsc.averages`, `fsc.wedge_average`; "divide": s / m where m ≥ 1) is available for
  checks; it is not the reported score.

## Units in records

Angles are in degrees in every record and table and in radians inside the maths; shifts are in voxels of the set's box;
resolutions are in Å.
