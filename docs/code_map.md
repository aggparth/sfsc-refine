# Code map: research code to package

The package was moved from the research repository at commit `af7426e` (the authors' working repository, not public).
The move changed only import statements; the syntax tree of every moved module was checked equal to the original after
mapping the module names. Later commits in this repository removed options outside the final protocol, unreached code
and working notes, and moved machine paths into `config/`; each such commit says what it removed and how it was checked.

Each module's docstring ends with `Was: <file>.`, the research-code file it came from. This table is generated from
those lines.

## `(top level)`

| Module | Was | What it holds |
|---|---|---|
| `sfsc_refine.config` | (new) | Machine-specific settings: data folders, external programs and the RELION machine |

## `data_prep`

| Module | Was | What it holds |
|---|---|---|
| `sfsc_refine.data_prep.apoferritin` | `apoferritin_prep.py` | Apoferritin EMPIAR-10171, series0015: own CTF-corrected bin-2 tomogram and the free (non-adsorbed) particles |
| `sfsc_refine.data_prep.checks` | `real_data_check.py` | Checks of the real data sets before any alignment run, plus the file readers and helpers the data-preparation modules share |
| `sfsc_refine.data_prep.groel` | `groel_prep.py` | Prepares GroEL for alignment with rotations and shifts, each label (class) as its own set |
| `sfsc_refine.data_prep.groel_mask` | `groel_mask_fit.py` | GroEL: which rotation of the mask fits each subtomogram's Fourier transform best |
| `sfsc_refine.data_prep.manifest` | `data_manifest.py` | Checksums of every input file the runs read, so that a result can be tied to the exact data |
| `sfsc_refine.data_prep.ribosome` | `ribosome_prep.py` | Prepares the two ribosome sets (unaligned and aligned), binned by 2, for alignment with rotations and shifts |
| `sfsc_refine.data_prep.ribosome_1400` | `ribosome_1400_prep.py` | Prepares the 1400 ribosome particles the way the unaligned 500 are prepared (data_prep.ribosome) |
| `sfsc_refine.data_prep.ribosome_flip` | `ribosome_flip_prep.py` | The pre-aligned ribosome set with the contrast inversion of tomogram 2 undone |

## `eman2`

| Module | Was | What it holds |
|---|---|---|
| `sfsc_refine.eman2.commands` | `s62_eman2_baseline.py` | Helpers for running the EMAN2 baseline: command wrapper, particle conversion and pose conversion |
| `sfsc_refine.eman2.settle` | `compare_10deg_eman2.py` | Rotation-residual statistics for comparing two sets of per-particle poses |

## `fsc`

| Module | Was | What it holds |
|---|---|---|
| `sfsc_refine.fsc.averages` | `real_score.py` | Map-based scoring helpers for real-data alignments: half-map sums, averages, and rigid registration of two maps |
| `sfsc_refine.fsc.halfmap` | `halfmap_score.py` | Gold-standard half-map FSC helpers: the honest score for an alignment run |
| `sfsc_refine.fsc.register` | `march_driver_trans.py` | Rigid registration (rotation and shift) of one map onto another, to put independently aligned half-maps in one frame |
| `sfsc_refine.fsc.volume` | `freq_marching/freq_marching_utils.py` | Volume helpers for registering half-maps: rotation, low-pass filtering and rotation search |
| `sfsc_refine.fsc.wedge_average` | `fsc_analysis.py` | Wedge-weighted Fourier average of rotated particles |

## `geometry`

| Module | Was | What it holds |
|---|---|---|
| `sfsc_refine.geometry.fast_rotate` | `fast_rotate.py` | Thread-parallel version of fsc.volume.rotate_volume |
| `sfsc_refine.geometry.interp_rotation` | `interp_rotation.py` | Particle rotation with a selectable interpolation method (CPU, scipy): rotated wedge masks, and the GPU tests' independent evaluation |
| `sfsc_refine.geometry.rotation` | `rotation_util.py` | Rotation matrices from Euler angles and the particle rotation geometry of the TomoMiner code base |
| `sfsc_refine.geometry.wedge_masks` | `mask_models.py` | Wedge masks for a rotated particle, three ways |

## `io`

| Module | Was | What it holds |
|---|---|---|
| `sfsc_refine.io.datasets` | `dataset_specs.py` | Data-set specifications: one place that knows how the data sets differ |
| `sfsc_refine.io.mrc` | `read_write_mrc.py` | Read and write MRC volumes in the 1024-byte header layout used by the particle files of the simulated and real data sets |
| `sfsc_refine.io.particles` | `particle_util.py` | Particle preprocessing helpers |
| `sfsc_refine.io.relion5` | `tools/relion5_io.py` | RELION 5 particle files in and out: STAR-file I/O, pseudo-subtomogram and weight-volume reading, pose conversion |

## `k_selection`

| Module | Was | What it holds |
|---|---|---|
| `sfsc_refine.k_selection.cutoff` | `c1b_cutoff_datadriven.py` | Shell cutoff K chosen from the data: the half-map FSC of the even and odd particles at the current poses |
| `sfsc_refine.k_selection.kratchet` | `kratchet.py` | Dynamic K: re-estimating the shell cutoff K during an optimisation from RELION's FSC (Fourier shell correlation) of the current |
| `sfsc_refine.k_selection.pair` | (new, 11 Dec 2026) | The two halves of a Dynamic-K run as one pair, seen from one half: the sync folder, the pair's plan file, the GPU turn, the starting K, and a heartbeat, so a half waiting for the other stops when the other has stopped |

## `objective`

| Module | Was | What it holds |
|---|---|---|
| `sfsc_refine.objective.core` | (`sfsc_gpu.py`, `sfsc_stream.py`) | The SFSC objective, its analytic gradient, the Adam steps and the run loop, shared by `gpu` and `stream` (one copy since 11 Dec 2026) |
| `sfsc_refine.objective.gpu` | `sfsc_gpu.py` | The objective with every particle held on the GPU (`objective.core` + `GpuRotator`) |
| `sfsc_refine.objective.shell_sfsc` | `objective_checks.py` | Shell-wise SFSC evaluation and the numerical helpers shared across the package (imported as `oc`) |
| `sfsc_refine.objective.stream` | `sfsc_stream.py` | The objective with the particles streamed through the GPU, and its weight-volume mode (`objective.core` + `StreamRotator`) |

## `optimise`

| Module | Was | What it holds |
|---|---|---|
| `sfsc_refine.optimise.checkpoint` | `ckpt.py` | Checkpoints for long optimiser runs |
| `sfsc_refine.optimise.passes` | `trans_fast.py` | Alignment with shifts in passes: re-centring between passes, and the restart-from-best rule |
| `sfsc_refine.optimise.so3` | `lie_algebra_utils.py` | Exponential map of so(3) (cupy): rotation vectors to rotation matrices, with the skew-symmetric map it uses |
| `sfsc_refine.optimise.trans_align` | `trans_align.py` | Helpers for the alignment with shifts: circular volume shifts, the standard variant, and EMAN2's shift convention |
| `sfsc_refine.optimise.transport` | `optimization_utils.py` | Parallel transport on SO(3) (cupy), with the skew-symmetric map and the exponential map it uses |

## `pipelines`

| Module | Was | What it holds |
|---|---|---|
| `sfsc_refine.pipelines.chlamy.pipeline` | `tools/chlamy_pipeline.py` | RELION 5 preprocessing driver for the Chlamydomonas (EMPIAR-11830) tilt series: motion correction to tomograms |
| `sfsc_refine.pipelines.chlamy.prepare` | `tools/chlamy_prepare.py` | RELION 5 project input for the Chlamydomonas (EMPIAR-11830) tilt series: links, mdocs and gain reference |
| `sfsc_refine.pipelines.chlamy.relion_steps` | `tools/chlamy_relion_steps.py` | RELION 5 steps for the Chlamydomonas set (EMPIAR-11830, tomograms tomo24 / 34 / 35 / 37 / 50), run on the RELION machine |
| `sfsc_refine.pipelines.chlamy.template_match` | `tools/chlamy_template_match.py` | Template matching for the Chlamydomonas (EMPIAR-11830) tomograms with pytom-match-pick, as TomoGuide (tomoguide.github.io, |
| `sfsc_refine.pipelines.global_search` | `global_search.py` | A coarse global search for starting poses: exhaustive rotational search with FFT shift search, on a GPU |
| `sfsc_refine.pipelines.real_baselines` | `real_baselines.py` | EMAN2 and RELION baselines on the real data sets |
| `sfsc_refine.pipelines.real_data` | `real_align.py` | Alignment of the real data sets (ribosome, GroEL and others) with the SFSC method plus per-particle shifts |
| `sfsc_refine.pipelines.simulated` | `five_cluster_from_start.py` | SFSC alignment (ours, plus shifts) of the simulated sets from EMAN2's, RELION's or the global search's poses |
| `sfsc_refine.pipelines.simulated_eman2` | `five_cluster_align.py` | EMAN2 alignment of the simulated clusters, per half, with the stop rule and resume logic shared by the EMAN2 runners |

## `relion`

| Module | Was | What it holds |
|---|---|---|
| `sfsc_refine.relion.baseline` | `relion_align.py` | RELION 3D auto-refine as a baseline on the simulated five-protein sets, plus the RELION angle / origin conversions |
| `sfsc_refine.relion.external_job` | `tools/ours_external.py` | Ours as a RELION 5 External job: the local-alignment step on 3D pseudo-subtomograms |
| `sfsc_refine.relion.iterations` | `five_cluster_iter_fsc.py` | Per-iteration poses of EMAN2 and RELION runs on the simulated five-protein sets, and the record of the chosen start iteration |
| `sfsc_refine.relion.pose_frames` | `tools/nested_pose_check.py` | Comparing the final rotations of runs on nested particle subsets, one global frame rotation removed |
| `sfsc_refine.relion.prepare` | `relion_prepare.py` | Prepare a real-data RELION run for the RELION machine without running it |
| `sfsc_refine.relion.runner` | (new, 11 Dec 2026) | RELION's programs without a shell (`RelionRunner`): relion_reconstruct, relion_mask_create, relion_postprocess as argument lists, each with its own log; a failure names the command and shows the end of its log; settings relion_bin, relion_mpi |
| `sfsc_refine.relion.score` | `relion_score.py` | Standard FSC scoring of poses with RELION's own tools |

## `utils`

| Module | Was | What it holds |
|---|---|---|
| `sfsc_refine.utils.figures` | `run_figures.py` | Figure helpers for each run: drawn only from what the run saved; nothing is re-run |
| `sfsc_refine.utils.paths` | `runs.py` | Where run outputs live, and how to find them: run-folder naming, lookup and the results index |
| `sfsc_refine.utils.provenance` | `provenance.py` | Capture how a result was produced, automatically, alongside the result |
| `sfsc_refine.utils.run_folder` | `benchmark.py` | Run-folder naming, the log tee and the code fingerprint |

## Shell scripts (`src/sfsc_refine/relion/scripts/`)

| Script | Was |
|---|---|
| `relion_refine.sh` | `relion_remote_11843.sh`, `relion_remote_apoferritin.sh`, `relion_remote_flip2.sh` (three copies that differed only in the run folder and the thread setting) |
| `relion_continue.sh` | `relion_remote_continue.sh` |
| `relion_step.sh` | `relion_remote_chlamy_step.sh` |

## Research code not carried over

- Optimisers and analyses outside the final protocol, removed in the first clean-up: `Riemannian_Adam_SAG.py`,
  `analytical_arm.py`, `analytical_fixed_frame.py`, `analytical/analytical_sfsc_bandwidth.py`, `sfsc_ga.py`, `sfsc_ga_rev.py`,
  `march_driver.py`, `fm_diagnostics.py`, `fm_weighted.py`, `rotation_utils_lie.py`, `init_pose.py`, `start_choice.py`,
  `check5_metrics.py`, `compare_10deg_cluster_fsc.py`, `five_cluster_score.py`, `PLOT_SFSC_ANALYSIS_gpu.py`,
  `relion_tests.py`, `review_changes.py`, `validate_alignment.py`.
- Options of the final pipelines that were not part of the final protocol, removed with their modules: point-group
  symmetry (`point_groups.py`, `sym_tools.py`) and the weighted and per-shell objective variants (`fm_weighted_trans.py`,
  `fm_diagnostics_trans.py`).
- The research repository's run map, benchmark harness and self-tests that read its run folders.
- The research repository's other files (analyses, development tests, one-off checks, plotting): not reached from the
  entry points of the final protocol, so not moved.

Results produced with the research code record its file names in their `provenance.json`; they are reproduced by that
repository at the commit the record names (see `docs/reproduce.md`).
