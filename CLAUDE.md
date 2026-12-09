# CLAUDE.md: SFSC refine

Read this first. It tells a new Claude session what this project is, where it stands, what the student wants on this
machine, and how the student wants you to work. Details are in README.md and docs/; this file points there.

## 1. The project in brief

- **Goal.** Align subtomograms (3D particles from cryo-electron tomography) by maximising the sum of the Fourier shell
  correlation over shells (SFSC; Singla et al. 2021) between the particles, and compare the result with EMAN2 and RELION 5
  on simulated and real data. Resolution is always read from a **RELION-built gold-standard FSC at its first 0.143
  crossing**, in Å.
- **Method** (docs/method.md): the exact SFSC gradient on the GPU (CuPy), Adam on SO(3) x R^3, passes with re-centring,
  and a shell cutoff K chosen between the two independent halves. **"Ours"** in this project means this method.
- **This repository** is the cleaned package of the research code (the research repository stays on the old machine; its
  history holds machine details, so it is not published). docs/code_map.md maps every module to the research file it
  came from. The CPU tests (tests/cpu) check that the package gives bit-identical results to the research code.
- **Data sets** (docs/data.md): simulated subtomograms of five proteins (10 and 40 degree cones), 80S ribosomes (several
  sets, including 1400 particles), GroEL, apoferritin (EMPIAR-10171) and *Chlamydomonas reinhardtii* tomograms
  (EMPIAR-11830). The data are not in the repository.
- **RELION 5 integration** (docs/relion_external_job.md): `sfsc-relion-external` runs ours as a RELION 5 External job
  on 3D pseudo-subtomograms.

## 2. Where things stand (10 Dec 2026)

- Package: installable (`pip install -e .`), 21 command-line programs (README "Usage").
- Tests (10 Dec): the 51 CPU tests pass on the development machine and on a second one; the 7 GPU tests pass on an NVIDIA
  RTX 4070 SUPER under WSL2. Run the CPU tests in their default mode (relative 1e-12); `SFSC_GOLDEN_EXACT=1` (bit for bit)
  holds only on the machine where the stored values were made.
- Not yet done: a numerical comparison of the package's GPU code with runs of the research code (tests/gpu/gpu_cases.py is
  the unused start of one); the GPU code was checked statement by statement when moved, and tests/gpu checks it against an
  independent NumPy evaluation and finite differences.
- Chlamydomonas: the RELION 5 pipeline (docs/data.md, "Chlamydomonas") was run on the old machines to bin-2
  pseudo-subtomograms (box 144, 3.82 Å per voxel, five tomograms: tomo24, 34, 35, 37, 50). The full run of ours as an
  External job on them was in progress on the old machine on 10 Dec: pass 1, about 190 accepted steps per half after
  2.4 days, K 37 throughout. RELION post-processing of the two halves at the start poses reported 14.87 Å.
  - Command used there (research code; the package's equivalent is `sfsc-relion-external` with the same options):
    `--in_parts Extract/job010/particles.star --in_3dref none --sbatch 10 --gbatch 8`, all else default (cap 3000 accepted
    steps per pass, 3 passes, starting K between halves, Dynamic K between halves, the halves taking turns on the GPU).
  - K setting chosen by the student for Chlamydomonas: **starting K between halves + Dynamic K between halves**.
- Report numbers came from the research code at many commits; the per-half commit record stays with the research
  repository. Rerunning a table with this package reproduces its protocol; bit-identical numbers are expected only where
  the code did not change since (to be checked half by half).

## 3. What the student wants on this machine

A fresh machine: nothing installed. The student will bring the Chlamydomonas data. If the machine runs Windows, do
everything inside Ubuntu under WSL2 (the package, RELION 5 and its scripts are Linux programs; the GPU works there through
the Windows NVIDIA driver, and no Linux NVIDIA driver may be installed inside WSL). In order:

1. **Install** (docs/install.md): conda env from environment.yml, `pip install -e ".[gpu,test]"`, then
   `CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/cpu` (about 20 s) and `python -m pytest -q tests/gpu` (needs the GPU).
2. **External programs** (docs/install.md section 2 has the versions used): RELION 5 with CUDA (used: 5.0.0 commit
   adfec8 on the GPU machine, 5.0.1 commit d476e6 on the CPU machine) and its Python environment for the tomography
   programs; Open MPI; IMOD (used: 4.11.25) for tilt-series alignment; pytom-match-pick 0.14.1 for template matching;
   EMAN2 2.99.70 only for the EMAN2 baseline. Then `cp config/paths.example.ini config/paths.local.ini` and fill it in;
   `python -m sfsc_refine.config` shows every setting. On a single machine leave `relion_host` empty (RELION runs locally).
3. **Data.** Two choices for Chlamydomonas, depending on what is to be reproduced:
   - the raw tilt series (EMPIAR-11830, six tilt series, about 33 GB): reruns the whole RELION pipeline
     (`sfsc-chlamy-prepare`, `sfsc-chlamy-pipeline`, `sfsc-chlamy-template-match`, `sfsc-chlamy-relion-steps`);
   - the bin-2 RELION project (particles about 39 GB): runs the External job directly.
   Check each copied set against its manifest (`sfsc-data-checks`).
4. **Checks before long runs**: a short External-job run (`--cap 3 --max_passes 1`) to measure time and memory, then the
   full run. Ask the student before starting either.

Ask the student which data were brought and what should run first; do not assume.

## 4. How the student wants you to work

These come from months of working together; follow them.

- **Language and form.** Reply in English only, even when the student writes in Hindi or Hinglish. Status questions get a
  short numbered to-do list (what you will do, what the student must do), one line each, no long recaps. Name things
  descriptively (no bare letter codes for arms, steps or proposals).
- **Plan first.** For any new task, first list what you will do and wait for the student's OK. Read-only checks are fine
  before that. Before scheduling runs, list exactly what will run, with ETAs from measured times of the same kind of job
  (state the basis), and wait for the OK. One task at a time.
- **Claims.** Label claims (a) established, with a citation, (b) reasoning from first principles, (c) speculation. Verify
  every reference before using it; never invent references, numbers or results. Report negative and withdrawn results in
  internal documents too.
- **Reproducibility.**
  - Commit before any run: the pipelines refuse a dirty tree (`provenance.require_clean_tree`); never use `--allow-dirty`
    for results. Edit and commit in one command when a runner may start jobs.
  - Every run writes its own dated folder with provenance (commit, command, versions), its figures (png and pdf) and the
    plotted data as JSON.
  - Keep a dated, human-readable WORKLOG.md of every change, new file and run (times from `date`, never estimated). Log
    text goes through quoted heredocs (`<<'EOF'`) so nothing in it is executed. If WORKLOG.md is tracked in this
    repository, write it without machine names, IP addresses or home paths (the privacy test reads every tracked file);
    machine-specific values belong in config/paths.local.ini, which git ignores.
  - Every new method or code piece gets its mathematics written down (docs/method.md or a maths log).
- **Results.** Resolution from the RELION-built FSC, first 0.143 crossing, in Å, two decimals. Tables bold the best value
  per column; ties marked. Comparisons must be fair: the same intervention on every arm, one difference per arm.
- **Processes and machines.**
  - Stop processes only by a verified PID (check `ps -o args -p PID` first, confirm afterwards); never `pkill` or kill by
    a `pgrep -f` pattern.
  - Never edit a bash script while it runs.
  - One GPU chain at a time; no ad-hoc GPU jobs beside a running chain.
  - Check free memory before large jobs; RELION's memory grows with threads and sampling. Keep a margin (the External
    job's `ram_margin`, default 26 GB).
  - `pip` into an environment with `PYTHONNOUSERSITE=1` so it cannot change user-site packages; do not set it for tests.
- **Privacy.** No IP address, machine username, home path or e-mail address in any tracked file
  (tests/cpu/test_privacy.py checks every tracked file). Commits are authored by the student (local git config) and end
  with the Co-Authored-By trailer for Claude. Do not publish anything (web pages, shared documents) without asking.

## 5. Where to look

| For | Read |
|---|---|
| Overview, usage, layout | README.md |
| The method and its mathematics | docs/method.md |
| Conventions (rotations, halves, units, FSC) | docs/conventions.md |
| Data sets, preparation, checks | docs/data.md |
| Installation, versions, settings | docs/install.md, config/paths.example.ini |
| The RELION 5 External job | docs/relion_external_job.md |
| Module map to the research code | docs/code_map.md |
| References (all verified) | docs/references.md |
