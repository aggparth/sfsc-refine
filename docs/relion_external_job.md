# SFSC alignment as a RELION 5 External job

The local-refinement step can run inside a RELION 5 tomography project as an **External** job. It takes RELION's 3D
pseudo-subtomograms and their poses, refines the poses of each half by SFSC gradient ascent on the GPU, and writes a particle
file (and optimisation set) that the next RELION job reads. RELION's own half split (`rlnRandomSubset`) is kept, so the result
stays gold-standard.

## Input it needs

- Particles from **Extract subtomos** with 3D output (not 2D stacks): CTF-premultiplied pseudo-subtomograms (`*_data.mrc`)
  and their weight volumes (`*_weights.mrc`). The job stops if the particles are 2D stacks or not premultiplied.
- Their poses (`rlnAngleRot/Tilt/Psi`, `rlnOrigin{X,Y,Z}Angst`), for example from a Refine3D at a coarser binning followed by
  extraction at the target binning.
- An NVIDIA GPU on the machine that runs the job, and RELION 5 on `PATH` (the job calls `relion_reconstruct` and
  `relion_postprocess` to measure K).

## Setting it up in the RELION GUI

In **External**:

| Field | Value |
|---|---|
| External executable | `sfsc-relion-external` (the full path from `which sfsc-relion-external` in the package's environment) |
| Input particles | the extraction's `particles.star` |
| Input 3D reference, Input mask | may be given; the job does not use them |
| Param1 ... (label / value) | optional settings from the table below, without the leading `--` |
| Number of threads | passed as `--j` |

RELION then calls

```bash
sfsc-relion-external --o External/jobNNN/ --in_parts Extract/jobMMM/particles.star [--in_3dref ...] [--in_mask ...] \
                     [--j THREADS] [--<label> <value> ...]
```

## What it does

1. Reads the particles (`io.relion5`): RELION's even box s becomes our odd box s + 1, poses are converted to ours
   ([conventions.md](conventions.md)).
2. Measures the **starting K between halves**: RELION's phase-randomised FSC of half 1 against half 2 at the input poses
   (cached in `<o>/k0ab.json`; [method.md](method.md), section 4).
3. Runs the two halves as two processes that take turns on the GPU, each with the streamed objective (`objective.stream`) in
   passes with re-centring, and **Dynamic K between halves** (K re-measured every 5 accepted steps from both halves' current
   poses; it only rises).
4. Writes, in `<o>/`: `particles.star` (the input file with the six pose columns replaced), `optimisation_set.star` (when the
   input has one beside it, or `--opt_set` is given), `RELION_OUTPUT_NODES.star`, `ours_external.json` (settings, K and its
   history, steps, code version), and `RELION_JOB_EXIT_SUCCESS`, or `RELION_JOB_EXIT_FAILURE` with the error in `run.err`.
   The log is `run.out`.

Before it starts, the job checks that the arrays of both halves fit in memory with `--ram_margin` GB left free, and stops
otherwise.

## Optional settings

| Label | Default | Meaning |
|---|---|---|
| `dynamic_k_every` | 5 | accepted steps between K measurements (Dynamic K); 0 keeps the starting K (the halves then run one after the other) |
| `k_stop` | converged | the only value: K is measured again whenever the optimiser stops, and a rise cancels the stop (`count` and `k_saturate` were removed) |
| `k` | | a fixed K instead of the measured one |
| `starting_k` | between_halves | how the starting K is measured: half A (RELION half 1) against half B (RELION half 2); the only value |

The labels `k_update` and `k0` (until 10 Dec 2026) still work: run.out notes the new name. The log calls the halves
"half A (RELION half 1)" and "half B (RELION half 2)".
| `cap` | 3000 | accepted-step ceiling per pass |
| `max_passes` | 3 | passes with re-centring |
| `sbatch`, `gbatch` | 40, 8 | particles per stream batch and per gradient batch; these set the GPU memory (each particle in a batch holds (2D)³ float64 spline coefficients, 195 MB at D = 145; measured: `sbatch 40` needs more than 11 GB, `sbatch 10 gbatch 8` about 9.2 GB at D = 145) |
| `weps` | 1e-3 | step of the central difference of the weight volume's interpolant |
| `gpu_turns` | 1 | the two halves take turns on the GPU (1) or run at the same time (0) |
| `ram_margin` | 26 | GB of system memory to leave free |
| `opt_set` | | path of the input optimisation set, if it is not beside the particles |
| `halves` | 1,2 | run one half only (tests; not with Dynamic K) |

## Status

The External job has been run on the Chlamydomonas set (EMPIAR-11830) with the research code this package was moved from. In
this repository its code is covered by the CPU tests (imports, RELION 5 file input and output); GPU tests of the optimiser are
not yet part of this repository.
