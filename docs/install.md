# Installation

## 1. The Python package

Linux with an NVIDIA GPU is needed for the alignment itself; everything else (data preparation, RELION and EMAN2 baselines,
scoring, the CPU tests) runs without a GPU.

```bash
git clone <repository URL> sfsc-refine && cd sfsc-refine
conda env create -f environment.yml          # Python 3.10, NumPy 1.26, SciPy, mrcfile, matplotlib, PyYAML, CuPy (CUDA 12)
conda activate sfsc-refine
pip install -e ".[test]"                     # the package, its command-line programs, pytest
```

Without conda: `pip install -e ".[gpu,test]"` installs the same packages from PyPI (`cupy-cuda12x` for the GPU).
The optional extra `torch` is needed only for `ShellSFSC.evaluate(reference=True)`, which recomputes the SFSC total with the
original implementation (`objective.sfsc_sums`); no pipeline calls it.

Check the installation:

```bash
CUDA_VISIBLE_DEVICES="" pytest tests/cpu      # 51 tests, about 25 s; no GPU, no data needed
python -m sfsc_refine.config                  # every setting, its value and where it came from
```

The CPU tests compare with stored values to relative 1e-12, since another machine's BLAS and FFT round differently in the
last digits (measured: up to 1.1e-16 between a Xeon Gold 6226R with pip's OpenBLAS and an i7-12700K with conda-forge's
NumPy). `SFSC_GOLDEN_EXACT=1` asks for bit-for-bit equality, which holds only on the machine where the values were made.

**Windows.** Use Ubuntu under WSL2 for everything (the package, RELION 5 and its scripts are Linux programs). The GPU works in
WSL2 through the normal Windows NVIDIA driver; do not install a Linux NVIDIA driver inside WSL (NVIDIA, *CUDA on WSL User
Guide*). Tested: `conda env create -f environment.yml` and both test folders in Ubuntu 26.04 under WSL2.

On a machine with an NVIDIA GPU, check the GPU objective and optimiser as well (needs the `gpu` extra, i.e. CuPy):

```bash
pip install -e ".[gpu,test]"
python -m pytest -q tests/gpu                 # add -s to print the measured differences
```

`tests/gpu` uses synthetic particles made from fixed seeds (no data, no RELION or EMAN2). It compares the GPU objective with
an independent NumPy evaluation and with the CPU-rotation objective (`objective.fast`), the streamed objective with the
GPU-resident one, and both gradients (also in the weight-volume mode of the RELION 5 External job) with central finite
differences, then runs `optimise.passes` end to end with `--code=gpu` and `--code=stream` and checks repeatability. The
tolerances and the reasons for them are in the module docstring of `tests/gpu/test_gpu_objective.py`. Without a visible GPU
the tests are skipped, not failed.

Tested with Python 3.10.12, NumPy 1.26.1, SciPy 1.15.3, CuPy 13.6.0, mrcfile 1.5.4, matplotlib 3.10.9 and PyYAML 5.4.1 on
Ubuntu 22.04 with an NVIDIA RTX 3090 (24 GB). The GPU objective needs memory for the particles' spline coefficients:
(2D)^3 x 8 bytes per particle held at once (D the box size; 48 MB at D = 91, 195 MB at D = 145).

## 2. External programs

Each is installed separately and named in `config/paths.local.ini` (section 3). Only the programs a pipeline uses are needed.

| Program | Version used | Used by | Setting |
|---|---|---|---|
| RELION 5 (tomography) | 5.0.0, commit adfec8 (CUDA build, GPU machine); 5.0.1, commit d476e6 (CPU build, RELION machine) | RELION baseline, RELION-built FSC scoring, Dynamic K, the External job, Chlamydomonas preprocessing | on `PATH`; `relion_env` for the RELION machine |
| RELION 5 Python environment | relion 5.0.1.dev17 (the environment RELION 5's tomography Python programs run in) | Chlamydomonas preprocessing (`sfsc-chlamy-pipeline`) | `relion5py_bin` |
| EMAN2 | 2.99.70 | EMAN2 baseline | `eman2_bin` |
| pytom-match-pick | 0.14.1 | Chlamydomonas template matching | `pytom_bin` |
| Open MPI | 4.1.2 | RELION's MPI programs | on `PATH` |

EMAN2 is run with `LD_LIBRARY_PATH` unset and its own `bin/` first on `PATH`, so its libraries do not clash with the system's.

## 3. Settings

Machine-specific values (data folders, program folders, the RELION machine) are not in the code. Each setting is read from
the environment variable `SFSC_<NAME>`, then from `config/paths.local.ini` (ignored by git; `SFSC_CONFIG` names another file),
then from a default:

```bash
cp config/paths.example.ini config/paths.local.ini      # then fill in what your runs need
```

`config/paths.example.ini` lists all 15 settings with their meaning. Relative paths are taken from the repository root;
`~` and `$VARS` are expanded. A run that needs a setting with no value stops and names it.

**The RELION machine.** RELION can run on a second machine reached by `ssh` with key login (`relion_host = user@host`); the
scoring and the Chlamydomonas steps then copy their job folders there and run the scripts in `src/sfsc_refine/relion/scripts/`.
With `relion_host` empty, the same scripts run locally. The scripts read two environment variables: `SFSC_RELION_ENV` (a file
sourced before each RELION command; setting `relion_env`) and `SFSC_MIN_FREE_GB` (stop RELION when free memory falls below
this; default 80).
