# Data

The data are not in this repository (the Chlamydomonas particles alone are about 39 GB). This page lists each data set, where
it comes from, the command that prepares it, and the checks that command makes. Folders are given relative to the settings
`source_data` (the data as received) and `data` (the prepared sets) of `config/paths.local.ini` ([install.md](install.md)).

Every prepared set is a folder with `particle_<k>.mrc`, `start_R.npy` (start rotations) and `manifest.json` (box, voxel size,
wedge, source files and checksums), plus one wedge-mask file. Each preparation also writes a run folder with its provenance and
checks.

## Overview

| Set (name in the code) | What | Particles | Box, voxel | Start poses | Source |
|---|---|---|---|---|---|
| `cone10_loc10`, `cone40_loc10` (and other cone sets) | simulated subtomograms of 5 proteins, rotations in a 10° or 40° cone, shifts | 5 proteins × 5 groups × 100 | 91³, 4 Å assumed | identity | simulation (origin: to be added) |
| `ribosome_unaligned` | 80S ribosomes in their original orientations, binned by 2 | 500 | 61³, 5.24 Å | identity | Singla et al. 2021 data, from the Khoshouei et al. 2017 laboratory |
| `ribosome_aligned` (`_flip2`) | the same laboratory's pre-aligned ribosomes, turned back to their own frames | 500 | 61³, 5.24 Å | the stored alignment | as above |
| `ribosome_1400_n500/_n1000/_n1400` | 1400 ribosomes, nested random subsets | 500, 1000, 1400 | 61³, 5.24 Å | identity | 1400-particle set (origin: to be added) |
| `groel_label0`, `groel_label1` | GroEL14/GroES7 and GroEL14 | 572 and 214 | 32³, 12 Å | the stored (PyTom) alignment | Förster et al. 2008, via Singla et al. 2021 |
| `apoferritin_free` | apoferritin, free (non-adsorbed) particles of tilt series 15 | 1156 | 49³, 4.68 Å | identity | EMPIAR-10171 |
| `empiar11843_t00293` | one tomogram of EMPIAR-11843 | 488 | 64³, 6.0 Å | identity | EMPIAR-11843 (its preparation is not part of this package) |
| Chlamydomonas | cytosolic 80S ribosomes from 5 tomograms, through the RELION 5 pipeline | | bin 4 (7.64 Å), then bin 2 (3.82 Å), box 144 | RELION's Refine3D | EMPIAR-11830 (Kelley et al. 2026) |

References: [references.md](references.md).

## Simulated cone sets

- **Content.** Five proteins (PDB 1FNT, 1BXR, 1QO1, 2GHO, 2IDB), 5 groups of 100 subtomograms each, box 91³, signal-to-noise
  ratio (SNR) 0.1 (0.01 for two further sets). Each particle is rotated by a random rotation within a cone of the given angle
  (`angle_range` 0, 10, 20 or 40°) and, in the `loc 10` sets, shifted by up to ±4.5 voxels per axis. One missing wedge for all
  particles (`<data>/wedge_mask.mrc`). True poses and true maps are known.
- **Folders.** `<data>/subtomograms_<angle>_degrees_cone_loc_<loc>/30/<SNR>/`, with `data_config.json` (true poses).
- **Voxel size.** The simulations carry no physical voxel size; 4 Å per voxel is assumed wherever a resolution is given in Å
  (shell s of the 91³ box is 364 / s Å).
- **Checks.** Conventions are fixed by tests on the data, not assumed: the wedge mask's orientation (the sets' own
  `wedge-mask.mrc` files read back with axes 0 and 2 swapped, so the shared mask is used), the decoding of the stored shifts,
  and a mirror on array axis 0 between some sets and their true maps (`gt_mirror_axis0` in `io.datasets`).
- **Not prepared here.** The sets are used as received; `python -m sfsc_refine.data_prep.manifest` records the checksums of the
  files the runs read (`docs/data_manifest.json`; `--check` recomputes them).

## Ribosome (500 unaligned, 500 pre-aligned)

- **Source.** The 80S ribosome subtomograms used by Singla et al. 2021 (Sec. 2.1.2), which come from the laboratory that
  recorded Khoshouei et al. 2017. `original_500/` holds 500 particles in their original orientations (192³ .em, 2.62 Å);
  `Pre-Aligned_Ribosome_Data/` holds 500 pre-aligned particles (122³) with one mask each.
- **Prepare.** `sfsc-prep-ribosome` (`python -m sfsc_refine.data_prep.ribosome`): Fourier-cropped to 5.24 Å and the central
  61³. Each pre-aligned particle's mask is a rotated wedge; its rotation Q_i is fitted (intersection over union 0.967-0.969 in
  the preparation run), the particle is turned back to its own frame, and its start pose is Q_i, so that every particle shares
  one wedge.
- **Contrast of tomogram 2.** In the pre-aligned set, the particles of one source tomogram have inverted contrast in shells
  13-17. `sfsc-prep-ribosome-flip` writes `ribosome_aligned_bin2_flip2` with that inversion undone. It reads the signs from a
  run folder written by a contrast-transfer-function check that is not part of this package (`--signs`); without that
  folder, this step cannot be rerun.
- **Voxel size.** The 5.24 Å label was checked by fitting EMD-3418 into a RELION map of this set at trial voxel sizes
  4.80-5.75 Å: best 5.15-5.20 Å, so the label holds to within 1-2 %.

## Ribosome, 1400 particles

- **Source.** 1400 ribosome subtomograms in their original orientations (`top_1400_particles_mrc/`, 192³, 2.62 Å) with one
  wedge mask (setting `ribosome_1400_source`).
- **Prepare.** `sfsc-prep-ribosome-1400`: binned as the 500 unaligned ribosomes. The files are ranked, so subsets are random
  and nested (one permutation; N = 500, 1000, 1400 are its first N), and the halves are nested too (250, 500 and 700 particles
  per half). The set's own wedge is used only if it agrees with the analytic ±60° wedge (intersection over union ≥ 0.95).

## GroEL

- **Source.** 786 GroEL subtomograms of Förster et al. 2008, as used by Singla et al. 2021 (`GroEL/` under `source_data`):
  32³, PyTom-aligned with 7-fold symmetry, one binarised mask each. The files are labelled 6 Å per voxel; the preparation uses
  the measured 12 Å (`data_prep.groel`). `data_prep.checks` reports the files as labelled.
- **Prepare.** First `sfsc-prep-groel-mask`: the stored masks do not belong to their particles (a particle's own mask holds
  more of its power than other masks in none of the 786 cases), so each particle's wedge orientation is fitted from its data.
  Then `sfsc-prep-groel`: one set per label, re-centred, turned back by the corrected mask orientations, one 66° wedge.
- **Dependency.** `data_prep.groel` reads the fit from a fixed run-folder name (`FIT_RUN` in the module). On a new machine,
  set it to the run folder that `sfsc-prep-groel-mask` wrote.

## Apoferritin (EMPIAR-10171)

`sfsc-prep-apoferritin` reconstructs tilt series 15 itself: IMOD alignment from the deposited Appion-Protomo parameters,
contrast-transfer-function correction by phase flipping (IMOD `ctfplotter` and `ctfphaseflip`), weighted back-projection at
bin 2 (4.68 Å), and the deposited non-adsorbed picks, box 49. Two gates stop the run: the bin-4 reconstruction must match the
deposited tomogram (median local correlation ≥ 0.8), and the defocus fits must agree. IMOD must be on `PATH`. The spherical
aberration (2.0 mm) is assumed; it is not in the metadata.

## Chlamydomonas reinhardtii (EMPIAR-11830)

The particles are made from the raw tilt series by RELION 5, following TomoGuide where it gives values:

1. `sfsc-chlamy-prepare`: links the EER frames, mdoc files and gain reference into a RELION project (nothing is copied or
   changed).
2. `sfsc-chlamy-pipeline`: motion correction, CTFFIND, IMOD patch-tracking alignment, tomograms at bin 4 (7.64 Å).
3. `sfsc-chlamy-template-match` (GPU): pytom-match-pick with TomoGuide's cytosolic-ribosome template.
4. `sfsc-chlamy-relion-steps` (the RELION machine): import, extraction, reconstruction, 3D classification, class selection,
   mask, Refine3D and post-processing at bin 4, then extraction and reconstruction at bin 2 (box 144) as 3D
   pseudo-subtomograms, the form the SFSC alignment reads ([relion_external_job.md](relion_external_job.md)).

Step 1 links six tilt series (tomo24, 25, 34, 35, 37, 50); the RELION steps use five of them (tomo24, 34, 35, 37, 50;
`TOMOS` in `pipelines.chlamy.relion_steps`). The class selection in step 4 is the user's (`--classes`).

## Reference maps and models (not read by the code)

EMD-3418, EMD-3419 and EMD-3420 (the Khoshouei et al. 2017 averages) and PDB 6SGC, 1AON, 1XCK and 1AEW were used to compare
maps by eye. Caveats: the 80S averages used 1400 subtomograms each and may not be our particles; the stored alignments came
from templates, so a map close to such a reference favours the start poses; our data have no CTF correction (except
apoferritin and the Chlamydomonas set).
