#!/usr/bin/env python3
"""SFSC refiner on the real data sets (ribosome, GroEL and others): the SFSC objective plus per-particle shifts.

Each half of a set is aligned from its start poses on the GPU by optimise.passes.passes, with the objective, batches and GPU turns
the planner chooses for this machine (--code=auto, the default since 11 Dec 2026: sfsc_refine.plan.choose; the pair's two halves
share one plan, written to its sync folder, and a resumed half keeps its checkpoint's objective; the first log lines say what was
chosen and why) or forced: --code=gpu (objective.gpu, every particle on the GPU) or --code=stream (objective.stream, the particles
streamed; the same numbers to rounding), both with the batches used before 11 Dec 2026. Translation on, re-centred between
passes, at most 3 passes of at most --cap accepted steps each (3000; a run reaching it is flagged).
K, the number of Fourier shells the objective uses, is measured by RELION between the halves (Dynamic K, k_selection.kratchet):
the starting K from the FSC of half A against half B at the start poses, then again every --dynamic-k-every accepted steps (5; 0
keeps the starting K) and wherever the optimiser stops; K only rises, and a rise at a stop continues the run on the new shells.
The two halves exchange their poses through a sync folder, so half A and half B run as two processes at the same time
(--halves=A and --halves=B); a half waiting for the other stops when the other has stopped or has written no heartbeat for
15 minutes (k_selection.pair; setting partner_timeout_min). --starting-k chooses how the starting K is computed: rule (default), by Dynamic K's own
between-halves check at the start poses; between-halves, once from both halves' start poses (k_selection.kratchet.gold_k0),
cached per set and start. Restarts (since 12 Dec 2026 the default; --no-restart-best: the run of before): each pass continues
from its best state when the last checks fell below it (optimise.passes.restart_pick); an unfinished half keeps the setting it
started with (optimise.passes.restart_setting); --restart-best still works, with a note. --gpu-turns makes the two
halves take turns on the GPU (with --code=auto the plan may also choose turns). Old spellings still work, with a note: --start-from (now --start), --k0=ab
(--starting-k=between-halves), --k-update (--dynamic-k-every).

Data sets (SETS; each is a folder of the data setting with manifest.json, particle_<k>.mrc, one wedge mask and start_R.npy):
  ribosome_unaligned   500 original-orientation ribosomes, 61^3 at 5.24 A, one wedge; start: identity, zero shifts
  ribosome_aligned     the 500 pre-aligned ribosomes turned back to their own frames; start R0_i = Q_i (the stored alignment, each
                       particle with its own mask), zero shifts
  groel_label0/1       GroEL14/GroES7 (572) and GroEL14 (214), 32^3 at 12 A, re-centred, turned back by their corrected mask
                       orientations; start R0_i = Q_i; wedge 66 deg
  further sets: the 121^3 ribosome at 2.62 A (ribosome_aligned_full), the 1400 ribosomes as nested random subsets of 500, 1000 and
  1400 particles in original orientations (ribosome_1400_n*), the same sets with the inversion of tomogram 2 undone (*_flip2),
  EMPIAR-10171 free apoferritin (apoferritin_free) and one tomogram of EMPIAR-11843 (empiar11843_t00293).
Halves: A = even particle index, B = odd, each aligned separately. Per half <run>/<set>/<half>/<folder>/ holds final_R.npy,
final_tau.npy (relative to the particles as stored), particle_index.npy, start_R.npy, record.json, provenance.json (the code of
the invocation that ran the half: commit, command line, versions; provenance_resume<k>.json for each later invocation that ran
the unfinished half again) and, for the sets started from
a stored alignment, final_R_rel_aligned.npy = Q_i^T R_i, the pose relative to the pre-aligned particle (identity at the start;
rotate(p_i, R_i) = rotate(a_i, Q_i^T R_i) in the pull convention). <folder> is "sfsc_<tag>" ("trans_<tag>" until 10 Dec 2026:
a run that already has a trans_<tag> folder for the set keeps using it).

Starts (--start; direct, the set's own start poses, is the default; for the others start_tau.npy is saved):
  global-search   the final poses of the package's global search with Dynamic K stored in the start run (stored:gs2_dk below:
                  pipelines.global_search with its default tag, stopped at its hand-over point, 7.5 deg by default; its
                  --handover=15|3.75 stops after the 15 deg rounds or runs the whole search). Until 12 Dec 2026 global-search read
                  the research code's search, stored:global_dk, which still reads that arm
  eman2:N         the poses of iteration N of EMAN2 re-centred, same half (<start run>/<set>/<half>/eman2_rc_work/poses_NN.npy,
                  xf_NN.json), converted as pipelines.real_baselines.save_half converts EMAN2's final poses: R0_i = Q_i R_frame,i,
                  tau0 = EMAN2's shift (axes reversed, signs +) minus its mean (the scoring removes the mean too)
  relion:N|final  the poses of RELION iteration N (relion_work/run/run_itNNN_data.star; final: run_data.star) of the start run,
                  converted by relion_poses; RELION's halves (rlnRandomSubset) are the halves used here
  stored:<method> the final poses of another method stored in the start run (<set>/<half>/<method>/final_R.npy, final_tau.npy;
                  e.g. stored:gs2_dk_after15, the global search's hand-over arm after the 15 deg rounds)
The starting K is measured with the start shifts applied. Mean start shifts are removed (a common shift only moves the map).

    python -m sfsc_refine.pipelines.real_data --init [--scratch=DIR]                       (prints RUN=<the run folder>)
    python -m sfsc_refine.pipelines.real_data --resume=RUN --set=SET --halves=A|B --tag=NAME [--code=auto|gpu|stream] [--data=DIR]
                          [--cap=3000] [--start=SPEC [--start-run=RUN: where the start run is, default RUN]]
                          [--dynamic-k-every=5] [--starting-k=rule|between-halves] [--no-restart-best] [--gpu-turns]
                          [--n=N --scratch=DIR: smoke tests only] [--allow-dirty]
Output: results/<date>/<run>/<set>/<half>/sfsc_<tag>/ per half as above.
"""
import contextlib
import json
import os
import sys
import time

import numpy as np

from sfsc_refine import config
from sfsc_refine.fsc import wedge_average as fa                  # before any output redirection: it reconfigures stdout on import
from sfsc_refine.objective import shell_sfsc as oc
from sfsc_refine import naming
from sfsc_refine.utils.errors import UserError, program

# the data setting (config/paths.local.ini or SFSC_DATA; default <repository>/DATA), read once at import; --data=DIR
# overrides it for one run (load)
DATA = config.get("data")
# the real data sets (io/datasets.json, "real"; the setting datasets_file adds more): name -> folder
from sfsc_refine.io import datasets as _datasets                    # noqa: E402
SETS = {name: os.path.join(DATA, e["folder"]) for name, e in _datasets.REAL.items()}
FAST_VARIANT = dict(grad_fields="rotated", step_rule="grow", stop_rel=1e-6)   # switches of the objective (objective.gpu, stream)
CAP = 3000


def set_dir(name, data_root=None):
    """The folder of real data set `name`: under the data setting, or under `data_root` (--data) when given."""
    return SETS[name] if data_root is None else os.path.join(data_root, os.path.basename(SETS[name]))


def load(name, data_root=None):
    """Particles, the set's one wedge mask (the manifest's file), start poses, manifest. The wedge's half angle is
    half_angle_of(manifest); the runs pass it to the objective (RunSettings.half_angle), so its analytic masks match the file."""
    from sfsc_refine.io.mrc import READ_mrc
    d = set_dir(name, data_root)
    man = json.load(open(os.path.join(d, "manifest.json")))
    P = np.stack([READ_mrc(os.path.join(d, f"particle_{k}.mrc")) for k in man["particles"]]).astype(np.float32)
    mask = READ_mrc(os.path.normpath(os.path.join(d, man["mask"])))
    return P, mask, np.load(os.path.join(d, "start_R.npy")), man


def half_angle_of(man):
    """The wedge's half angle (deg) of a real data set: its manifest's, 60 if absent (the ribosome)."""
    return float(man.get("half_angle", 60.0))


def relion_poses(star, Q, idx, sub):
    """(R, tau, RELION's pixel size) of the particles idx (one half; RELION's rlnRandomSubset sub: A 1, B 2) from a RELION data
    star file, converted as pipelines.real_baselines.run_relion converts run_data.star: relion.baseline.ours_from_relion at
    RELION's own pixel size (its optics table), then R = Q_i R_frame,i as real_baselines.save_half; tau in voxels."""
    from sfsc_refine.relion import baseline as ral
    got = {int(r["rlnImageName"].split("/p")[-1].split(".")[0]): r for r in ral.read_star_block(star, "particles")}
    opt = ral.read_star_block(star, "optics")
    px = float((opt[0] if isinstance(opt, list) else opt)["rlnImagePixelSize"])
    old, ral.APIX = ral.APIX, px
    try:
        R, T = [], []
        for i in idx:
            r = got[int(i)]
            if int(r["rlnRandomSubset"]) != sub:
                raise UserError(f"particle {i}: rlnRandomSubset {r['rlnRandomSubset']}, expected {sub}: "
                                "the RELION run used another half split")
            Ri, ti = ral.ours_from_relion(*(float(r[k]) for k in ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi",
                                                                 "rlnOriginXAngst", "rlnOriginYAngst", "rlnOriginZAngst")))
            R.append(Ri); T.append(ti)
    finally:
        ral.APIX = old
    return np.einsum("nij,njk->nik", Q[np.asarray(idx)], np.array(R)), np.asarray(T, dtype=np.float64), px


START_HELP = "direct, global-search, eman2:N, relion:N, relion:final or stored:METHOD"


def restarts_of(argv, every):
    """Restarts on or off for this invocation: on by default (12 Dec 2026), off with --no-restart-best; --restart-best, the option
    of before, still works with a note. Restarts need the Dynamic K checks: with --dynamic-k-every=0 they are off (a note), unless
    --restart-best was given (an error, as before)."""
    if "--restart-best" in argv and "--no-restart-best" in argv:
        raise UserError("--restart-best and --no-restart-best: give one")
    if "--restart-best" in argv:
        print("note: --restart-best is the default since 12 Dec 2026 (the option still works)", file=sys.stderr)
    on = "--no-restart-best" not in argv
    if on and every <= 0:
        if "--restart-best" in argv:
            raise UserError("--restart-best needs --dynamic-k-every > 0")
        print("note: no restarts (they need the Dynamic K checks, --dynamic-k-every > 0)", file=sys.stderr)
        on = False
    return on


def old_start(v):
    """--start-from=v (the option's name until 10 Dec 2026) as a --start value."""
    return "eman2:" + v.split(":", 1)[1] if v.startswith("eman2_rc:") else v      # stored:global_dk stays that arm (12 Dec 2026)


def start_spec(v):
    """The internal start spec of --start=v (None: the set's own start poses). The spec is recorded (start_from) and names the
    starting-K cache (k0ab_<spec>.json), as it did before the option was renamed."""
    if v in (None, "direct"):
        return None
    if v == "global-search":                    # the package's search (default tag); stored:global_dk until 12 Dec 2026
        return "stored:gs2_dk"
    if v.startswith("eman2:"):
        return "eman2_rc:" + v.split(":", 1)[1]
    if v.startswith(("relion:", "stored:")):
        return v
    raise UserError(f"--start={v}: {START_HELP}")


def eman2_start(src, name, h, sel, Q, spec):
    """(R0, tau0, record entries) of one half from EMAN2 re-centred's poses of iteration N (spec 'eman2_rc:N') in run folder src
    (see the module docstring, 'Starts'); or from another method's stored final poses ('stored:<method>'), or from RELION's
    poses of iteration N ('relion:N', 'relion:final'). The mean shift is removed from tau0 (a common shift only moves the map)."""
    from sfsc_refine.eman2 import commands as eb
    if spec.startswith("relion:"):
        # RELION's poses of iteration N, <src>/<set>/relion_work/run/run_itNNN_data.star ('final': run_data.star, which must
        # give the stored RELION poses), converted as the RELION import converts run_data.star (relion_poses); RELION's halves
        # are the halves used here (rlnRandomSubset, asserted); the mean shift is removed as for the EMAN2 start
        it = spec.split(":", 1)[1]
        star = src / name / "relion_work" / "run" / ("run_data.star" if it == "final" else f"run_it{int(it):03d}_data.star")
        R_, tau, px = relion_poses(star, Q, sel, {"A": 1, "B": 2}[h])
        m = tau.mean(0)
        return R_, tau - m, dict(start_from=spec, start_iteration=it, start_run=str(src), start_star=str(star.relative_to(src)), relion_pixel_size_A=px,
                                 start_shift_mean_removed_vox=[float(x) for x in m],
                                 start_shift_median_vox=float(np.median(np.linalg.norm(tau - m, axis=1))))
    if spec.startswith("stored:"):
        # another method's final poses, as stored in this run (<set>/<half>/<method>/final_R.npy, final_tau.npy: this package's
        # convention, relative to the set's particles); the mean shift is removed as for the EMAN2 start
        m_ = spec.split(":", 1)[1]
        d = naming.find_arm(src, name, h, m_)
        full = np.load(d / "particle_index.npy")
        if not np.array_equal(full[:len(sel)], sel):
            raise UserError(f"{m_}'s half holds other particles")
        R_, tau = np.load(d / "final_R.npy")[:len(sel)], np.asarray(np.load(d / "final_tau.npy"), dtype=np.float64)[:len(sel)]
        m = tau.mean(0)
        return R_, tau - m, dict(start_from=spec, start_run=str(src), start_shift_mean_removed_vox=[float(x) for x in m],
                                 start_shift_median_vox=float(np.median(np.linalg.norm(tau - m, axis=1))))
    tag, it = spec.split(":")
    if tag != "eman2_rc":
        raise UserError(f"--start: {START_HELP} (spec {spec})")
    it = int(it)
    full = np.asarray(json.load(open(naming.find_arm(src, name, h, tag) / "record.json"))["particle_index_within_cluster"])
    if not np.array_equal(full[:len(sel)], sel):
        raise UserError("EMAN2's half holds other particles")
    d = naming.find_arm(src, name, h, f"{tag}_work")
    Rf = np.load(d / f"poses_{it:02d}.npy")[:len(sel)]
    _, t = eb.poses_from(d / f"xf_{it:02d}.json", len(full))
    tau = np.asarray(t, dtype=np.float64)[:len(sel), ::-1]       # EMAN2's shift: axes reversed, signs + (see pipelines.real_baselines)
    m = tau.mean(0)
    return np.einsum("nij,njk->nik", Q[sel], Rf), tau - m, dict(start_from=spec, start_run=str(src), start_shift_mean_removed_vox=[float(x) for x in m],
                                                                start_shift_median_vox=float(np.median(np.linalg.norm(tau - m, axis=1))))


def run_half(Ph, mask, R0, d, cap, k_update, tau0=None, half_angle=60.0, choice=None):
    """One half: optimise.passes.passes from (R0, tau0) on the GPU with the objective and batches of `choice` (plan.RunChoice;
    None: objective.gpu with the default batches) and the FAST_VARIANT switches, re-centred between passes, at most 3 passes; K
    from k_update (Dynamic K between halves); the wedge's half angle (deg) in the run settings."""
    from sfsc_refine import plan as pl
    from sfsc_refine.objective.settings import RunSettings
    from sfsc_refine.optimise import passes as tf
    choice = pl.RunChoice("gpu", False, source="default") if choice is None else choice
    code = choice.code
    K = int(k_update.K)
    R, tau, info = tf.passes(Ph, mask, R0, tau0, str(d), K, cap=cap, max_passes=3, recenter=True, variant=FAST_VARIANT,
                             code=code, k_update=k_update, settings=RunSettings(half_angle=half_angle, **choice.settings()))
    np.save(d / "final_tau.npy", tau)
    return R, dict(K=K, cap=cap, variant_switches=FAST_VARIANT,
                   accepted=int(sum(p["accepted"] for p in info)), passes=info, evaluations=int(sum(p["evaluations"] for p in info)),
                   sfsc_start=float(info[0]["J_start"]), sfsc_end=float(info[-1]["J_end"]), hit_cap=bool(any(p["accepted"] >= cap for p in info)),
                   code=f"optimise.passes.passes (objective.{code}.run), from the set's start poses (pipelines.real_data; "
                        f"{choice.text()})", run_choice=dict(code=code, turns=choice.turns, gbatch=choice.gbatch,
                                                              sbatch=choice.sbatch, cache_gb=choice.cache_gb, source=choice.source))


def arm_folder(out, name, tag):
    """The arm folder's name for --tag=tag: sfsc_<tag>, or trans_<tag> (the name until 10 Dec 2026) when run `out` already has
    that folder for the set in either half and no sfsc_<tag>, so a finished half is skipped and an unfinished one resumes, and
    both halves use the same name (their sync folder is named after it)."""
    new, old = f"sfsc_{tag}", f"trans_{tag}"
    have = lambda f: any(naming.arm_dir(out, name, h, f).exists() for h in ("A", "B"))
    return old if have(old) and not have(new) else new


def _options():
    from sfsc_refine.utils.cli import Options
    gone = "not in this package (removed: symmetry, soft poses, the pose prior, the shift switches, phase-null, step-scale, " \
           "transform, a given K, the count stop)"
    return Options(values=("resume", "set", "halves", "tag", "code", "data", "cap", "start", "start-run", "dynamic-k-every",
                           "starting-k", "k-rule", "k-stop", "n", "scratch"),
                   renamed={"start-from": ("start", old_start), "k-update": ("dynamic-k-every", None),
                            "k0": ("starting-k", {"ab": "between-halves"})},
                   flags=("init", "restart-best", "no-restart-best", "gpu-turns", "allow-dirty"),
                   removed={k: gone for k in ("method", "sym", "sym-axis", "sym-noise", "soft", "prior", "shift-shells",
                                              "freeze-shifts-after-pass", "phase-null", "seed", "step-scale", "transform", "K",
                                              "k-saturate")},
                   prog="sfsc-real")


OPTIONS = _options()


@program
def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    from sfsc_refine.utils import run_folder as B
    from sfsc_refine.pipelines import simulated_eman2 as fca
    from sfsc_refine.utils import provenance as provenance
    from sfsc_refine.utils import paths as runs
    from pathlib import Path
    args = OPTIONS.parse(sys.argv[1:])        # stops on an unknown, removed or malformed option
    scratch = args.get("scratch")
    provenance.require_clean_tree("--allow-dirty" in sys.argv or scratch is not None)
    prov_files = [config.package_file(__file__), "data_prep/ribosome.py", "optimise/trans_align.py", "optimise/passes.py",
                  "objective/core.py", "objective/gpu.py", "objective/stream.py", "objective/settings.py", "k_selection/kratchet.py",
                  "objective/shell_sfsc.py"]
    if "--init" in sys.argv:
        out, _ = oc.run_folder("real-align", scratch=scratch)
        if scratch is None:
            oc.write_provenance(str(out), prov_files, dict(sets=SETS, cap_default=CAP,
                                halves="A = even index, B = odd; each aligned separately from the set's start poses"))
        print(f"RUN={out if scratch else out.name}", flush=True)
        return
    out = Path(args["resume"]) if os.path.isabs(args["resume"]) else runs.RESULTS_HOME / args["resume"]
    logs = out if os.path.isabs(args["resume"]) else runs.LOGS_HOME / args["resume"]
    logs.mkdir(parents=True, exist_ok=True)
    name = args["set"]
    if name not in SETS:
        raise UserError(f"--set={name}: unknown set; known sets: {', '.join(SETS)}")
    want = args.get("halves", "A,B").split(",")
    cap = int(args.get("cap", CAP))
    n_half = int(args["n"]) if "n" in args else None
    code = args.get("code", "auto")                             # auto (the planner) | gpu | stream (forced)
    from sfsc_refine import plan as pl
    if code not in pl.CODES:
        raise UserError(f"--code={code}: auto, gpu or stream (the CPU path was removed)")
    if "tag" not in args:
        raise UserError("--tag=NAME is needed: the half's folder is sfsc_<NAME>")
    folder = arm_folder(out, name, args["tag"])
    if args.get("start", "").endswith(":chosen"):
        raise UserError("--start=...:chosen was removed: give the iteration (eman2:N, relion:N)")
    start = start_spec(args.get("start"))                       # ours from another method's poses (see eman2_start)
    src = None if start is None else (out if "start-run" not in args else runs.RESULTS_HOME / args["start-run"])
    if not (args.get("k-rule", "gold") == "gold" and args.get("k-stop", "converged") == "converged"):
        raise UserError("K is measured between halves and stops when converged (--k-rule=gold, --k-stop=converged; "
                        "the other rules were removed)")
    sk = args.get("starting-k", "rule")                         # rule: Dynamic K's own between-halves check at the start poses;
    if sk not in ("rule", "between-halves"):                    # between-halves: kratchet.gold_k0 at both halves' starts, cached
        raise UserError("--starting-k=rule|between-halves")
    kr_args = dict(every=int(args.get("dynamic-k-every", 5)), rule="gold", stop="converged",   # rule, stop: recorded (the only
                   k0={"rule": "rule", "between-halves": "ab"}[sk])                            # ones); k0 as recorded before
    if not (n_half is None or scratch is not None):
        raise UserError("--n is for smoke tests only")
    restart_best = restarts_of(sys.argv, kr_args["every"])
    from sfsc_refine.utils import progress                     # progress.log, progress/<arm>.json, README.md and figures
    with open(logs / f"real-align_{name}_{'-'.join(want)}.log", "a", encoding="utf-8") as lf, \
            progress.Tracker(logs, run_dir=out, cap=cap, stop_rel=FAST_VARIANT["stop_rel"]) as prog:
        tee = B._Tee(lf, sys.__stdout__, prog)
        with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
            P, mask, R0_all, man = load(name, args.get("data"))
            for h, idx in fca.halves(len(P)).items():
                if h not in want:
                    continue
                sel = idx if n_half is None else idx[:n_half]
                key = f"{name}/{h}/{folder}"
                d = naming.arm_dir(out, name, h, folder)
                if (d / "final_R.npy").exists():
                    print(f"[{key}] done before; skipped", flush=True)
                    continue
                d.mkdir(parents=True, exist_ok=True)
                naming.write_arm_config(d, "sfsc-real", name, name, h, folder)   # what this arm is
                if scratch is None:                         # this invocation's code, in the arm folder (see oc.write_arm_provenance)
                    oc.write_arm_provenance(str(d), prov_files, dict(arm=key))
                from sfsc_refine.optimise import passes as tp_      # an unfinished half keeps its restart setting
                tp_.restart_setting(d, restart_best)
                from sfsc_refine.k_selection import pair as kp  # the pair's sync folder: plan, GPU turn, starting K, heartbeat
                pair = kp.HalfPair(out / name / f"kr_sync_{folder}", h, log=lambda m: print(m, flush=True), log_file=lf.name).start()
                from sfsc_refine.optimise import passes as tp   # the objective, batches and turns (plan.choose), in plan.json;
                n_max = max(len(ii if n_half is None else ii[:n_half]) for ii in fca.halves(len(P)).values())   # the pair's plan
                problem = pl.Problem(n_max, P.shape[-1])                                                         # in its sync folder
                choice = pl.choose(code, problem, turns=True if "--gpu-turns" in sys.argv else None, pair_file=pair.plan_file,
                                   checkpoint_code=tp.code_of_checkpoint(d), by=f"half {h}", log=lambda m: print(m, flush=True))
                pl.record(d, problem, choice, log=lambda m: print(m, flush=True))
                print(f"[{key}] {len(sel)} particles, start {time.strftime('%H:%M')}", flush=True)
                t0 = time.time()
                R0h, tau0, sinfo = (R0_all[sel], None, {}) if start is None else eman2_start(src, name, h, sel, R0_all, start)
                from sfsc_refine.k_selection import kratchet as krm   # K0 and every later K by RELION, between the halves
                kr_ = krm.KRatchet(d / "kr", kr_args["every"], sel, out / name / "relion_work", R0_all, h, pair.sync,
                                   P.shape[-1], log=lambda m: print(m, flush=True))
                kr_.pair = pair                                 # a wait at a check stops when the other half has stopped
                if restart_best:                                # each pass continues from its best state (the default)
                    kr_.restart_best = True
                if choice.turns:                                # the two halves of the pair take turns on the GPU
                    kr_.turn = pair.gpu_turn()
                if kr_args["k0"] == "ab":                       # K0 once from both halves' start poses (A vs B), cached
                    Hk = {hh: (ii if n_half is None else ii[:n_half]) for hh, ii in fca.halves(len(P)).items()}
                    st_ = {}
                    for hh, ii in Hk.items():
                        if hh == h:
                            Rh_, th_ = R0h, tau0
                        elif start is None:
                            Rh_, th_ = R0_all[ii], None
                        else:
                            Rh_, th_, _ = eman2_start(src, name, hh, ii, R0_all, start)
                        st_[hh] = dict(idx=ii, R=Rh_, tau=np.zeros((len(ii), 3)) if th_ is None else th_)
                    skey = (start or "stored").replace(":", "_") + ("" if n_half is None else f"_n{n_half}")
                    K0, j0, f0, ex0 = pair.starting_k(out / name / f"k0ab_{skey}.json", out / name / f"k0ab_work_{skey}",
                                                      st_["A"], st_["B"], out / name / "relion_work", R0_all, P.shape[-1])
                    kr_.set_initial(K0, j0, f0, ex0)
                else:
                    kr_.initial(R0h, tau0)
                R, info = run_half(P[sel], mask, R0h, d, cap, kr_, tau0, half_angle=half_angle_of(man), choice=choice)
                info.update(sinfo)
                info.update(**({} if not getattr(kr_, "restart_best", False) else dict(restart_best=True, restarts=kr_.restarts)))
                info.update(k_ratchet=dict(kr_args, **kr_.state()), K_end=int(kr_.K),
                            K_rule=f"Dynamic K: RELION on this machine, FSC between the halves, every {kr_args['every']} accepted steps "
                                   "and at every stop of the optimiser; K only rises, a rise cancels the stop")
                kr_.finish(R, np.load(d / "final_tau.npy"))     # the final poses for the other half's remaining checks
                pair.close("done")                              # the other half no longer waits for this one's heartbeat
                np.save(d / "final_R.npy", np.asarray(R))
                np.save(d / "particle_index.npy", sel)
                np.save(d / "start_R.npy", R0h)
                if tau0 is not None:
                    np.save(d / "start_tau.npy", tau0)
                if _datasets.REAL[name]["save_relative_poses"]:   # started from a stored alignment (io/datasets.json)
                    np.save(d / "final_R_rel_aligned.npy", np.einsum("nji,njk->nik", R0_all[sel], np.asarray(R)))
                info["half_angle_deg"] = half_angle_of(man)
                r = dict(cluster=0, half=h, method=folder, dataset=name, n=len(sel), particle_index_within_cluster=sel.tolist(),
                         ids=[man["particles"][i] for i in sel], wall_minutes=(time.time() - t0) / 60, shared_machine=True, **info)
                oc.dump(d / "record.json", r)
                print(f"[{key}] done in {r['wall_minutes']:.1f} min: K {info['K_end']} (from K0 {info['K']}), accepted {info['accepted']}, passes {len(info['passes']) or 'none (one run)'}"
                      + (", HIT THE CAP" if info["hit_cap"] else ""), flush=True)
                import cupy as cp
                cp.get_default_memory_pool().free_all_blocks()
    print(f"output -> {out}")


if __name__ == "__main__":
    main()
