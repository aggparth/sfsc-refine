# CLAUDE.md: SFSC refiner (package sfsc-refine)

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

## 2. Where things stand (12 Dec 2026)

- Package: installable (`pip install -e .`), 21 command-line programs (README "Usage").
- Tests: the 300 CPU tests (pytest count, 12 Dec) pass on the development machine; the 15 GPU tests passed on an NVIDIA
  RTX 4070 SUPER under WSL2 at the global search commit of 11 Dec (the 12 Dec change below touches no GPU code; to be run
  again), among them reference trajectories (within 1e-12 of the stored
  ones on that GPU model) and the memory model against measured peaks. Run the CPU tests in their default mode (relative 1e-12);
  `SFSC_GOLDEN_EXACT=1` (bit for bit) holds only on the machine where the stored values were made.
- Package against the research code (10 Dec): the package's runs of two research commands (unaligned ribosome; simulated
  10 degree cone) followed the research runs (first steps within 1e-13 relative); the record stays with the research
  repository. The GPU code is also checked against an independent NumPy evaluation and finite differences (tests/gpu).
- New since the first published version: the machine profile and planner (`sfsc-plan`; since phase 3 step 3 it chooses
  how runs use the GPU, below); the memory model calibrated per GPU model
  (src/sfsc_refine/memory_calibration/<gpu>.json: RTX 4070 SUPER and RTX 3090; on another GPU run
  tests/gpu/calibrate_memory.py first; without a file the planner uses the largest coefficients of the calibrated
  models, the most cautious choice, not a measurement); progress files and `sfsc-watch`; one name per term (`--start`,
  `--starting-k`, `--dynamic-k-every`; External job labels `--starting_k`, `--dynamic_k_every`; old spellings still
  work; arm folders sfsc_<tag>); the CPU path and the experiment options the final method does not use removed.
- Fixed on 10 Dec: with `--code=stream` (real-data and simulated pipelines) a rise of K inside a pass took effect only from
  the next pass. The External job was never affected (it had its own fix), so the Chlamydomonas runs are not affected.
- Done 11 Dec (phase 3 step 1): run settings travel with the objective (`objective.settings.RunSettings`: shells, batch
  sizes, weight volumes, wedge half angle, float32 host copy); a K rise calls `Objective.set_shells` on the running
  objective; `StreamRatchet` removed; the old module names (`objective.gpu.SHELLS`, `objective.stream.SBATCH`, ...) raise
  with the setting to use. Numbers unchanged (before/after on one RTX 3090 within run-to-run noise); checkpoints of the
  earlier code still resume.
- Done 11 Dec (phase 3 step 2): one objective core (`objective/core.py`: the score, gradient, Adam steps and run loop);
  `objective/gpu.py` and `objective/stream.py` keep only how the particles are held (and stream's weight-volume mode).
  Removed (never reachable; the constructors asserted them off): symmetry, soft poses, the per-particle noise term,
  grad_fields "stored", SHELL_W. Numbers unchanged (RTX 3090 before/after within run-to-run noise), checkpoints of
  earlier code resume, peak GPU memory 0.3 MiB lower on the test cases. Run provenance now lists objective/core.py and
  objective/settings.py.
- Done 11 Dec (phase 3 step 3): the planner chooses how to run by default. Pipelines: `--code=auto` (default) picks the
  objective (gpu or stream), the batches, the stream cache and whether the halves take turns; the two halves of a pair share
  one plan (pair_plan.json in the pair's sync folder, written by the first half); a resumed half keeps its checkpoint's
  objective; `--code=gpu|stream` and `--gpu-turns` force the earlier behaviour exactly (gradient batch 8, stream batch 40, no
  cache). External job: without `--sbatch`/`--gbatch` the planner chooses batches and cache (run_plan.json); either option
  forces the earlier batches. Every arm writes plan.json (what was used, and what the planner would choose now). The score and
  gradients do not depend on the batches or cache (tests/gpu, RTX 3090: every planner setting within 6e-16 relative).
- Done 11 Dec (phase 3 step 4): the two halves as one pair (`k_selection.pair.HalfPair`: sync folder, plan file, GPU turn,
  starting K, heartbeat) in the real-data and simulated pipelines and the External job. Each half writes
  heartbeat_<half>.json in the sync folder every minute; a half waiting at a K check stops (PartnerGone) when the other
  half's heartbeat says it stopped with an error, or is older than the setting partner_timeout_min (15). Heartbeats from an
  earlier attempt do not count, so the earlier limits (4 h, 12 h with turns) still apply until the other half starts again.
  A check's lock names its owner; a lock left by an earlier attempt is removed by the waiting half (before, a resumed
  pipeline pair waited on it without end, S-211). Numbers unchanged.
- Fixed 11 Dec (S-210): `relion.prepare` replaced subprocess.run for the whole process, so RELION arm config.json files it
  wrote have commit null (and a stray command.txt appeared in the package folder); run_relion now takes `launch`.
- Done 11 Dec (phase 3 step 5): RELION through one helper without a shell (`relion.runner.RelionRunner`: argument lists,
  each program's output in its own log, a failure names the command and shows the end of its log; settings relion_bin,
  relion_mpi, both empty by default = PATH, no MPI, as before). The starting K and every Dynamic K check use one computation
  (`kratchet.fsc_between_halves`; before, written twice). Same RELION arguments as before (CPU test with fake programs).
- Done 11 Dec (final check of phase 3, RTX 4070 SUPER): runs capped at 5 accepted steps per pass matched the research
  runs, the package's runs of 10 Dec and, with K checked every 2 steps so that K rose inside a pass, the K-fix commit
  (objective within 2e-13 relative, the same K at every check, poses within 1.2e-9 degree). One full run of the unaligned
  ribosome command followed the research run to the end (the same steps per pass, the same K at all checks, final poses
  within 1e-5 degree). With `--code=gpu` and no `--gpu-turns` the two ribosome halves at once did not fit the 12 GB GPU
  (no accepted step in 12 min); with `--gpu-turns` they ran, and the planner (`--code=auto`) chooses turns there. Phase 3
  is complete.
- Global search (11-12 Dec, `sfsc-global-search`): both halves searched together, round by round, in either K mode; the
  poses of every round kept; hand-over arms <tag>_after15 / _after7p5 / _after3p75 for the grid steps that ran. Since
  12 Dec (the student's choice) the search stops at its hand-over point, `--handover=7.5` by default (the six 15 degree
  rounds and the 7.5 degree round); `--handover=15` stops after the 15 degree rounds, `--handover=3.75` (or `full`) runs the
  whole search as before. Dynamic K is now its default mode (`--mode=fixed` keeps K; `--fixed-k=N` alone means fixed).
  `--start=global-search` (real-data and simulated pipelines) reads this search's arm (gs2_dk, the default tag); it read the
  research code's search (global_dk) until 12 Dec, which `--start=stored:global_dk` (simulated: `--start=global_dk`) still
  reads. A tag searched before with another hand-over point stops the program (give another --tag, or start from its
  hand-over arm with --start=stored:<tag>_after<step>).
- Restarts (12 Dec): on by default in the real-data and simulated pipelines (each pass continues from its best state when its
  last checks fell below it); `--no-restart-best` gives the run of before; `--restart-best` still works with a note. The student's
  decision after nine reruns of the hand-over runs (unaligned 500 on the RTX 4070 SUPER, corrected 250 per half on the RTX 3090)
  all passed the rule written before them (none coarser than without restarts by more than 0.3 RELION shell; six finer by
  0.05-2.16 shells). An unfinished half keeps the setting it started with (`optimise.passes.restart_setting`; a half begun before
  12 Dec ran without restarts unless its command had --restart-best). Simulated folders end in _rb with restarts, as before. The
  RELION External job has no restarts (unchanged).
- Open: a half stopped by a signal (kill, timeout) leaves its heartbeat at "running", so its partner waits out
  partner_timeout_min instead of stopping at once.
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

The machine: an NVIDIA GB300 (Grace CPU, **aarch64**, Blackwell Ultra GPU), Ubuntu 24.04, nothing installed for this project.
The student's plan (10 Dec): bring only the **bin-2 Chlamydomonas particles** and run **ours as the External job on the GPU**.
The RELION preprocessing is not rerun here. Each step below needs the student's OK before it starts.

**This is not the student's machine** (a shared account; the student: "I am not the owner ... whatever has to be done must be
inside my folder; I cannot do system-level stuff"). Ask for the path of the student's folder; everything goes under it:
- **Always ask before deleting or changing anything** that already exists (data, results, logs, the repository's files,
  installed software, settings), and wait for the answer (the student, 10 Dec: "always ask before deleting or changing
  anything"). New files inside the folder for a step the student has agreed to are fine.
- No sudo, no apt, no system-wide installs, no services, nothing in /etc or /usr.
- Nothing in the account's home folder: no edits to its dotfiles (.bashrc, .profile, .gitconfig, .condarc), no keys or
  known_hosts in its ~/.ssh, no packages in its ~/.local, no environments or package caches in its conda installation.
- How: an own Miniforge (conda-forge's installer for aarch64, batch mode, prefix inside the folder), never `conda init`;
  a file `env.sh` in the folder, sourced at the start of each session, that puts the folder's programs first on PATH and
  points every cache into the folder: `XDG_CACHE_HOME`, `PIP_CACHE_DIR`, `CONDA_PKGS_DIRS`, `CUPY_CACHE_DIR`,
  `MPLCONFIGDIR`, plus `PYTHONNOUSERSITE=1` (so the account's own ~/.local packages never mix in; here it is right for tests
  too). ssh ignores $HOME, so git's ssh command names the key and a known_hosts file inside the folder explicitly
  (`-i <key> -o IdentitiesOnly=yes -o UserKnownHostsFile=<folder file>`). conda may still note new environments in a
  one-line list in the account's ~/.conda; say so to the student.
- GPU and CPU are shared with other users: check `nvidia-smi` and the load before starting anything, use only what the
  run needs, and stop only processes of ours by a verified PID.

1. **Access and identity.** The repository is private; this machine reaches it with its own deploy key, kept inside the
   student's folder and used through the repository's `core.sshCommand`. Set the repository-local `user.name` and
   `user.email` to the student's (ask), never the machine account's.
2. **Install** (docs/install.md): `conda env create -f environment.yml` (conda-forge builds for linux-aarch64; if a pinned
   package is missing on aarch64, report it rather than silently changing versions), `pip install -e ".[gpu,test]"`, then
   `CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/cpu` and `python -m pytest -q tests/gpu`. The GPU tests are the first
   check that CuPy works on this GPU: CuPy publishes aarch64 builds, but no source found states support for Blackwell Ultra.
   If they fail, show the error and propose the fix (likely a newer CuPy) before changing anything.
3. **RELION 5.** The External job calls only `relion_reconstruct`, `relion_mask_create` and `relion_postprocess` (K between
   the halves). A CPU-only build without the GUI is enough. Build the version the old machine used, **5.0.0 commit adfec8**,
   so that the first numbers compare directly (RELION's installation page: CMake older than 3.27 for RELION 5.0.x). Build
   from source inside the folder with an install prefix there; take missing build tools (CMake, a C++ compiler, MPI,
   libtiff) from conda-forge into the folder rather than the system, and let RELION build its own FFTW. No tested RELION
   build on Grace was found; report problems rather than guess.
4. **Data.** The student copies, keeping RELION's relative paths under one project folder:
   - `Extract/job010/` (39 GB): `particles.star`, `optimisation_set.star`, and `Subtomograms/tomo*/<n>_data.mrc` and
     `<n>_weights.mrc` for 3431 particles from tomograms tomo24, 34, 35, 37 and 50 (3D pseudo-subtomograms, box 144,
     3.82 Å per voxel);
   - `Tomograms/job011/tomograms.star` (8 KB; named by the optimisation set).
   Check that every `_rlnImageName` in particles.star exists with its weights file.
5. **Timing run**, from the project folder:
   `sfsc-relion-external --o External/job001_timing/ --in_parts Extract/job010/particles.star --in_3dref none --sbatch 10 --gbatch 8 --cap 3 --max_passes 1`.
   Measure time per accepted step, GPU memory and system memory. First reproducibility check: the starting K (K0) should be
   37 and RELION's post-processing of the two halves at the start poses 14.87 Å, as on the old machine (same particles,
   poses and RELION version; the last digits of the FSC curve may differ between machines).
6. **Full run**: the same command without `--cap` and `--max_passes` (defaults: 3000 accepted steps per pass, 3 passes,
   starting K and Dynamic K between halves, the halves taking turns on the GPU). On the old machine (RTX 3090, 24 GB,
   sbatch 10, gbatch 8) pass 1 took about 18 min per accepted step (191 steps in 57.7 h). This GPU has far more memory, so
   larger batches may be faster: without `--sbatch` and `--gbatch` the planner chooses batches and the stream cache from the
   GPU's free memory (run_plan.json records the choice). The GB300 has no memory calibration file, so the planner uses the
   largest coefficients of the calibrated GPUs; run tests/gpu/calibrate_memory.py there first if allowed. The machine is
   shared: cap what the job may use with the setting gpu_memory_gb (environment SFSC_GPU_MEMORY_GB), or the cache may take
   most of the free GPU memory. Keep `--ram_margin` for system memory.

## 4. How the student wants you to work

These come from months of working together; follow them.

- **Language and form.** Reply in English only, even when the student writes in Hindi or Hinglish. Status questions get a
  short numbered to-do list (what you will do, what the student must do), one line each, no long recaps. Name things
  descriptively (no bare letter codes for arms, steps or proposals).
- **Plan first.** For any new task, first list what you will do and wait for the student's OK. Read-only checks are fine
  before that. Never delete or change existing files, data or software without asking first. Before scheduling runs, list exactly what will run, with ETAs from measured times of the same kind of job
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
