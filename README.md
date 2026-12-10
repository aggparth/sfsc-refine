<div align="center">

# SFSC refiner

**Subtomogram alignment by gradient ascent on the spectral SNR-based Fourier shell correlation**

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![CUDA 12](https://img.shields.io/badge/GPU-CUDA%2012-76b900)
![RELION 5](https://img.shields.io/badge/RELION-5-orange)
![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)

[Method](docs/method.md) · [Install](docs/install.md) · [Data](docs/data.md) · [Conventions](docs/conventions.md) ·
[RELION External job](docs/relion_external_job.md) · [Reproduce](docs/reproduce.md) · [References](docs/references.md)

</div>

> [!NOTE]
> **Status: research code, cleaned for release.** The package was moved from the authors' research repository without
> changing its behaviour: the move was checked statement by statement, and the CPU tests reproduce the research code's numbers
> (bit for bit on the machine where the reference values were made; to relative 1e-12 on another machine, whose BLAS and FFT
> round differently). The GPU tests (`tests/gpu`) pass on an NVIDIA RTX 4070 SUPER (Ubuntu under WSL2, CuPy 13.6): the GPU
> objective agrees with an independent NumPy evaluation and with the CPU-rotation path to rounding, its gradients with finite
> differences, and repeated runs with each other. The GPU code has not been compared numerically with runs of the research
> code; it was checked statement by statement when moved.

## Overview

In subtomogram averaging, thousands of noisy 3D particles cut from cryo-electron tomograms are rotated and shifted into a
common frame and averaged. Each particle misses a wedge of Fourier space, and the result is judged by the Fourier shell
correlation (FSC) between two independently processed halves.

The **SFSC refiner** treats alignment as one optimisation problem per half. It adjusts the rotations and shifts of *all* particles
of the half together to maximise the spectral signal-to-noise-ratio-based FSC (SFSC) of Singla et al. (2021), a missing-wedge
aware score of how consistent the aligned particles are, shell by shell. The gradient with respect to every pose is exact and
computed on the GPU. Only the Fourier shells that the data support are used: that number, K, is measured from the FSC and
may rise during the run.

The package also contains everything around that step: data preparation for the sets used; RELION 5 and EMAN2 baselines run
under the same half split; scoring of every method's poses by the same RELION-built gold-standard FSC; a RELION 5 External job
that runs the alignment inside a RELION tomography project; and a RELION 5 pipeline for the *Chlamydomonas reinhardtii*
data set EMPIAR-11830.

## How it works

```mermaid
flowchart LR
    P["particles + wedge<br/>(one half)"] --> S["start poses<br/>(stored / identity /<br/>EMAN2 or RELION iteration)"]
    S --> K0["starting K<br/>(FSC = 0.143 shell)"]
    K0 --> O["gradient ascent on SFSC<br/>over shells 1..K<br/>(rotations + shifts)"]
    O -->|"every 5 accepted steps"| DK["Dynamic K:<br/>RELION FSC at current poses<br/>K ← max(K, K_new)"]
    DK --> O
    O -->|"end of pass"| RC["re-centre particles<br/>(whole voxels)"]
    RC -->|"≤ 3 passes"| O
    RC --> F["final poses →<br/>RELION-built<br/>gold-standard FSC"]
```

| Step | What happens | Code |
|---|---|---|
| Objective | per-shell spectral SNR η_r from the wedge-weighted particle sums; SFSC = Σ_{r=1..K} η_r / (2 + η_r) | `objective/core.py` (`gpu.py`, `stream.py`) |
| Rotation | Fourier oversampling ×2, then cubic B-spline, so every pose is interpolated alike | `geometry/interp_rotation.py` |
| Gradient | exact, for every rotation (right perturbations on SO(3)) and shift; common rotation and shift removed | `objective/core.py` |
| Update | Adam on SO(3) × R³ with parallel transport; a step is kept only if SFSC rises | `objective/core.py`, `optimise/` |
| K | starting K and Dynamic K from RELION's FSC between the halves; K only rises | `k_selection/` |
| Score | RELION reconstructs both halves from each method's poses; resolution at the first FSC = 0.143 crossing | `relion/score.py` |

Details and equations: [docs/method.md](docs/method.md).

## How it differs from the baselines

| | RELION 5 (Refine3D) | EMAN2 (e2spt_align) | SFSC refiner |
|---|---|---|---|
| What is optimised | each particle's pose against a reference map (probabilistic orientation search) | each particle's pose against the current average (correlation) | the SFSC of all particles of a half, jointly |
| Reference map | yes, updated each iteration | yes, updated each iteration | none: the score is computed from the particles themselves |
| Search | sampled orientations and shifts | sampled orientations and shifts | continuous gradient ascent from a start (local) |
| Frequencies used | limited by the FSC at each iteration | all, or a set limit (`--maxres`) | shells 1..K, K measured from the FSC, rising only |
| Halves | gold-standard | aligned separately here | aligned separately |

The SFSC refiner is a *local* refiner: it needs a start within reach, such as the data's stored alignment or an iteration of
EMAN2 or RELION ([method.md](docs/method.md), section 5).

## Installation

```bash
git clone <repository URL> sfsc-refine && cd sfsc-refine
conda env create -f environment.yml && conda activate sfsc-refine
pip install -e ".[test]"
CUDA_VISIBLE_DEVICES="" pytest tests/cpu            # 52 tests, ~25 s, no GPU and no data needed
python -m pytest -q tests/gpu                       # on a GPU machine, with pip install -e ".[gpu,test]"
cp config/paths.example.ini config/paths.local.ini  # then set your data folders and programs
```

RELION 5, EMAN2 and pytom-match-pick are installed separately and are needed only by the pipelines that use them.
Versions, GPU memory and settings: [docs/install.md](docs/install.md).

## Usage

Every program is a command installed with the package; its options are described in its module's docstring, which
`<program> --help` prints (help never starts work).

| Task | Command |
|---|---|
| Align a simulated set (from identity, an EMAN2 or RELION iteration, or a global search) | `sfsc-simulated` |
| Align a real data set (ribosome, GroEL, apoferritin, ...) | `sfsc-real` |
| Coarse global search for starting poses | `sfsc-global-search` |
| EMAN2 baseline (simulated / real) | `sfsc-eman2-simulated`, `sfsc-baselines-real` |
| RELION baseline | `sfsc-relion-prepare`, `sfsc-relion-baseline` |
| Score any method's poses by RELION-built gold-standard FSC | `sfsc-relion-score` |
| SFSC alignment as a RELION 5 External job | `sfsc-relion-external` ([guide](docs/relion_external_job.md)) |
| *Chlamydomonas* (EMPIAR-11830) RELION 5 pipeline | `sfsc-chlamy-prepare`, `sfsc-chlamy-pipeline`, `sfsc-chlamy-template-match`, `sfsc-chlamy-relion-steps` |
| Data preparation and checks | `sfsc-prep-*`, `sfsc-data-checks`, `sfsc-data-manifest` |

A real-data run, one half at a time:

```bash
sfsc-real --init                                          # prints RUN=<run folder>
sfsc-real --resume=<run folder> --set=ribosome_unaligned --halves=A --tag=demo
sfsc-real --resume=<run folder> --set=ribosome_unaligned --halves=B --tag=demo
```

Each run writes a dated folder under `results/` with each half's final poses, a `record.json` and the logs.
`provenance.json` records how a result was made: git commit and whether the tree was clean, command line, program and
library versions, GPU, and a fingerprint of the numerical code. The run folder has one for `--init`, and each half's folder
has one for the invocation that ran it (`provenance_resume1.json`, ... for any later invocation that continued it).

## Data

The data are not in the repository. The sets used are simulated subtomograms of five proteins, 80S ribosomes (Khoshouei
et al. 2017, as used by Singla et al. 2021), GroEL (Förster et al. 2008), apoferritin (EMPIAR-10171) and *Chlamydomonas
reinhardtii* tomograms (EMPIAR-11830; Kelley et al. 2026). Sources, preparation commands and checks: [docs/data.md](docs/data.md).

## Reproducing the results

[docs/reproduce.md](docs/reproduce.md) maps each table of the comparison report to the run folders behind it and to the commit
of the research code that produced them. Research-code file names map to modules here in [docs/code_map.md](docs/code_map.md).

## Repository layout

```
src/sfsc_refine/
├── objective/     SFSC and its exact gradient on the GPU (resident and streamed)
├── optimise/      passes with re-centring, SO(3) maths, checkpoints
├── k_selection/   the shell cutoff K: even/odd rule, starting K and Dynamic K between halves
├── geometry/      rotation and interpolation, missing-wedge masks, Fourier cropping
├── fsc/           FSC curves, wedge-weighted averages, map registration
├── io/            MRC, particles, RELION 5 STAR files and pseudo-subtomograms, data-set definitions
├── relion/        RELION baseline, RELION-built FSC scoring, the External job, RELION shell scripts
├── eman2/         EMAN2 baseline commands
├── pipelines/     simulated, real data, global search, Chlamydomonas
├── data_prep/     preparation and checks of each data set
├── utils/         run folders, provenance, figures
└── config.py      machine-specific settings (config/paths.local.ini, SFSC_* variables)
tests/cpu/         regression values from the research code, RELION 5 I/O, settings, packaging, privacy
tests/gpu/         GPU objective, gradients and optimiser on synthetic data (skipped without a GPU)
docs/              method, conventions, data, installation, reproduction, references
```

## Citation

Please cite this software ([CITATION.cff](CITATION.cff)) and the paper that defines the SFSC:

> Singla J, White KL, Stevens RC, Alber F. Assessment of scoring functions to rank the quality of 3D subtomogram clusters from
> cryo-electron tomography. *J Struct Biol* 213(2):107727 (2021).
> [doi:10.1016/j.jsb.2021.107727](https://doi.org/10.1016/j.jsb.2021.107727)

The baselines and tools used are cited in [docs/references.md](docs/references.md).

## Licence

MIT; see [LICENSE](LICENSE).
