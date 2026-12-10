#!/usr/bin/env python3
"""SFSC refiner on the real data sets (ribosome, GroEL and others): the SFSC objective plus per-particle shifts.

Each half of a set is aligned from its start poses on the GPU (objective.gpu; --code=stream: objective.stream, the same numbers
with the particles streamed through the GPU) by optimise.passes.passes: translation on, re-centred between passes, at most 3
passes of at most --cap accepted steps each (3000; a run reaching it is flagged).
K, the number of Fourier shells the objective uses, is measured by RELION between the halves (Dynamic K, k_selection.kratchet):
the starting K from the FSC of half A against half B at the start poses, then again every --k-update accepted steps (5; 0 keeps
the starting K) and wherever the optimiser stops; K only rises, and a rise at a stop continues the run on the new shells. The two
halves exchange their poses through a sync folder, so half A and half B run as two processes at the same time (--halves=A and
--halves=B). --k0 chooses how the starting K is computed: rule (default), by the ratchet's own between-halves check at the start
poses; ab, once from both halves' start poses (k_selection.kratchet.gold_k0), cached per set and start. --restart-best lets each
pass continue from its best state (under test). --gpu-turns makes the two halves take turns on the GPU.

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
rotate(p_i, R_i) = rotate(a_i, Q_i^T R_i) in the pull convention). <folder> is "trans_<tag>".

Starts other than the set's own start poses (--start-from; start_tau.npy is saved):
  eman2_rc:N      the poses of iteration N of EMAN2 re-centred, same half (<start run>/<set>/<half>/eman2_rc_work/poses_NN.npy,
                  xf_NN.json), converted as pipelines.real_baselines.save_half converts EMAN2's final poses: R0_i = Q_i R_frame,i,
                  tau0 = EMAN2's shift (axes reversed, signs +) minus its mean (the scoring removes the mean too)
  relion:N|final  the poses of RELION iteration N (relion_work/run/run_itNNN_data.star; final: run_data.star) of the start run,
                  converted by relion_poses; RELION's halves (rlnRandomSubset) are the halves used here
  stored:<method> the final poses of another method stored in the start run (<set>/<half>/<method>/final_R.npy, final_tau.npy)
The starting K is measured with the start shifts applied. Mean start shifts are removed (a common shift only moves the map).

    python -m sfsc_refine.pipelines.real_data --init [--scratch=DIR]                       (prints RUN=<the run folder>)
    python -m sfsc_refine.pipelines.real_data --resume=RUN --set=SET --halves=A|B --tag=NAME [--code=gpu|stream] [--data=DIR]
                          [--cap=3000] [--start-from=SPEC [--start-run=RUN: where the start run is, default RUN]]
                          [--k-update=5] [--k0=rule|ab] [--restart-best] [--gpu-turns]
                          [--n=N --scratch=DIR: smoke tests only] [--allow-dirty]
Output: results/<date>/<run>/<set>/<half>/trans_<tag>/ per half as above.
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

# the data setting (config/paths.local.ini or SFSC_DATA; default <repository>/DATA), read once at import; --data=DIR
# overrides it for one run (load)
DATA = config.get("data")
SETS = dict(ribosome_unaligned=os.path.join(DATA, "ribosome_unaligned_bin2"),
            ribosome_aligned=os.path.join(DATA, "ribosome_aligned_bin2"),
            groel_label0=os.path.join(DATA, "groel_label0_prep"),
            groel_label1=os.path.join(DATA, "groel_label1_prep"),
            ribosome_aligned_full=os.path.join(DATA, "ribosome_aligned_full"),    # 121^3 at 2.62 A
            ribosome_1400_n500=os.path.join(DATA, "ribosome_1400_n500"),           # the 1400 ribosomes, nested subsets
            ribosome_1400_n1000=os.path.join(DATA, "ribosome_1400_n1000"),         # in original orientations
            ribosome_1400_n1400=os.path.join(DATA, "ribosome_1400_n1400"),
            ribosome_aligned_flip2=os.path.join(DATA, "ribosome_aligned_bin2_flip2"),   # tomogram 2's inversion undone
            ribosome_unaligned_flip2=os.path.join(DATA, "ribosome_unaligned_bin2_flip2"),   # unaligned 500, same correction
            ribosome_1400_n500_flip2=os.path.join(DATA, "ribosome_1400_n500_flip2"),       # 1400 subsets, same correction
            ribosome_1400_n1000_flip2=os.path.join(DATA, "ribosome_1400_n1000_flip2"),
            ribosome_1400_n1400_flip2=os.path.join(DATA, "ribosome_1400_n1400_flip2"),
            apoferritin_free=os.path.join(DATA, "apoferritin_free_bin2"),          # EMPIAR-10171 free particles
            empiar11843_t00293=os.path.join(DATA, "empiar11843_t00293"))     # EMPIAR-11843, one tomogram
STREAM = False   # True for --code=stream: the --code=gpu path with the streamed objective (objective.stream)
FAST_VARIANT = dict(grad_fields="rotated", step_rule="grow", stop_rel=1e-6)   # switches of the objective (objective.gpu, stream)
CAP = 3000


def set_dir(name, data_root=None):
    """The folder of real data set `name`: under the data setting, or under `data_root` (--data) when given."""
    return SETS[name] if data_root is None else os.path.join(data_root, os.path.basename(SETS[name]))


def load(name, data_root=None):
    """Particles, the set's one wedge mask (the manifest's file), start poses, manifest. The wedge's half angle (manifest,
    60 deg if absent: the ribosome) is set in geometry.wedge_masks for this process, so the objective's analytic masks match the
    file."""
    from sfsc_refine.geometry import wedge_masks as mm
    from sfsc_refine.io.mrc import READ_mrc
    d = set_dir(name, data_root)
    man = json.load(open(os.path.join(d, "manifest.json")))
    P = np.stack([READ_mrc(os.path.join(d, f"particle_{k}.mrc")) for k in man["particles"]]).astype(np.float32)
    mask = READ_mrc(os.path.normpath(os.path.join(d, man["mask"])))
    mm.HALF_ANGLE_DEG = float(man.get("half_angle", 60.0))
    return P, mask, np.load(os.path.join(d, "start_R.npy")), man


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
            assert int(r["rlnRandomSubset"]) == sub, (i, r["rlnRandomSubset"])
            Ri, ti = ral.ours_from_relion(*(float(r[k]) for k in ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi",
                                                                 "rlnOriginXAngst", "rlnOriginYAngst", "rlnOriginZAngst")))
            R.append(Ri); T.append(ti)
    finally:
        ral.APIX = old
    return np.einsum("nij,njk->nik", Q[np.asarray(idx)], np.array(R)), np.asarray(T, dtype=np.float64), px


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
        d = src / name / h / m_
        full = np.load(d / "particle_index.npy")
        assert np.array_equal(full[:len(sel)], sel), f"{m_}'s half holds other particles"
        R_, tau = np.load(d / "final_R.npy")[:len(sel)], np.asarray(np.load(d / "final_tau.npy"), dtype=np.float64)[:len(sel)]
        m = tau.mean(0)
        return R_, tau - m, dict(start_from=spec, start_run=str(src), start_shift_mean_removed_vox=[float(x) for x in m],
                                 start_shift_median_vox=float(np.median(np.linalg.norm(tau - m, axis=1))))
    tag, it = spec.split(":")
    assert tag == "eman2_rc", spec
    it = int(it)
    full = np.asarray(json.load(open(src / name / h / tag / "record.json"))["particle_index_within_cluster"])
    assert np.array_equal(full[:len(sel)], sel), "EMAN2's half holds other particles"
    d = src / name / h / f"{tag}_work"
    Rf = np.load(d / f"poses_{it:02d}.npy")[:len(sel)]
    _, t = eb.poses_from(d / f"xf_{it:02d}.json", len(full))
    tau = np.asarray(t, dtype=np.float64)[:len(sel), ::-1]       # EMAN2's shift: axes reversed, signs + (see pipelines.real_baselines)
    m = tau.mean(0)
    return np.einsum("nij,njk->nik", Q[sel], Rf), tau - m, dict(start_from=spec, start_run=str(src), start_shift_mean_removed_vox=[float(x) for x in m],
                                                                start_shift_median_vox=float(np.median(np.linalg.norm(tau - m, axis=1))))


def run_half(Ph, mask, R0, d, cap, k_update, tau0=None):
    """One half: optimise.passes.passes from (R0, tau0) on the GPU (objective.gpu, or objective.stream for --code=stream) with the
    FAST_VARIANT switches, re-centred between passes, at most 3 passes; K from k_update (Dynamic K between halves)."""
    from sfsc_refine.optimise import passes as tf
    K = int(k_update.K)
    R, tau, info = tf.passes(Ph, mask, R0, tau0, str(d), K, cap=cap, max_passes=3, recenter=True, variant=FAST_VARIANT,
                             code="stream" if STREAM else "gpu", k_update=k_update)
    np.save(d / "final_tau.npy", tau)
    return R, dict(K=K, cap=cap, variant_switches=FAST_VARIANT,
                   accepted=int(sum(p["accepted"] for p in info)), passes=info, evaluations=int(sum(p["evaluations"] for p in info)),
                   sfsc_start=float(info[0]["J_start"]), sfsc_end=float(info[-1]["J_end"]), hit_cap=bool(any(p["accepted"] >= cap for p in info)),
                   code=f"optimise.passes.passes (objective.{'stream' if STREAM else 'gpu'}.run), from the set's start poses "
                        f"(pipelines.real_data --code={'stream' if STREAM else 'gpu'})")


def _options():
    from sfsc_refine.utils.cli import Options
    gone = "not in this package (removed: symmetry, soft poses, the pose prior, the shift switches, phase-null, step-scale, " \
           "transform, a given K, the count stop)"
    return Options(values=("resume", "set", "halves", "tag", "code", "data", "cap", "start-from", "start-run", "k-update", "k0",
                           "k-rule", "k-stop", "n", "scratch"),
                   flags=("init", "restart-best", "gpu-turns", "allow-dirty"),
                   removed={k: gone for k in ("method", "sym", "sym-axis", "sym-noise", "soft", "prior", "shift-shells",
                                              "freeze-shifts-after-pass", "phase-null", "seed", "step-scale", "transform", "K",
                                              "k-saturate")},
                   prog="sfsc-real")


OPTIONS = _options()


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
                  "objective/gpu.py", "objective/stream.py", "k_selection/kratchet.py", "objective/shell_sfsc.py"]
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
    assert name in SETS, name
    want = args.get("halves", "A,B").split(",")
    cap = int(args.get("cap", CAP))
    n_half = int(args["n"]) if "n" in args else None
    method = "trans"                                            # ours + shifts; the output folder is trans_<tag>
    code = args.get("code", "gpu")                              # gpu | stream
    if code == "stream":                                        # the GPU path with the streamed objective
        global STREAM
        STREAM, code = True, "gpu"
    assert code == "gpu", f"--code={code}: gpu or stream (the CPU path was removed)"
    assert "tag" in args, "--tag=NAME is needed: the half's folder is trans_<NAME>"
    folder = method + f"_{args['tag']}"
    start = args.get("start-from")                              # ours from another method's poses (see eman2_start)
    assert start is None or not start.endswith(":chosen"), "--start-from=...:chosen was removed: give the iteration (eman2_rc:N, relion:N)"
    src = None if start is None else (out if "start-run" not in args else runs.RESULTS_HOME / args["start-run"])
    assert args.get("k-rule", "gold") == "gold" and args.get("k-stop", "converged") == "converged", \
        "K is measured between halves and stops when converged (--k-rule=gold, --k-stop=converged; the other rules were removed)"
    kr_args = dict(every=int(args.get("k-update", 5)), rule="gold", stop="converged",   # rule, stop: recorded (the only ones)
                   k0=args.get("k0", "rule"))                   # rule: the ratchet's own between-halves check at the start poses;
    assert kr_args["k0"] in ("rule", "ab"), "--k0=rule|ab"       # ab: kratchet.gold_k0 at both halves' starts, cached
    assert n_half is None or scratch is not None, "--n is for smoke tests only"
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
                d = out / name / h / folder
                if (d / "final_R.npy").exists():
                    print(f"[{key}] done before; skipped", flush=True)
                    continue
                d.mkdir(parents=True, exist_ok=True)
                if scratch is None:                         # this invocation's code, in the arm folder (see oc.write_arm_provenance)
                    oc.write_arm_provenance(str(d), prov_files, dict(arm=key))
                from sfsc_refine import plan as pl          # advisory: the machine and the plan, in plan.json
                pl.record(d, pl.Problem(len(sel), P.shape[-1]), log=lambda m: print(m, flush=True))
                print(f"[{key}] {len(sel)} particles, start {time.strftime('%H:%M')}", flush=True)
                t0 = time.time()
                R0h, tau0, sinfo = (R0_all[sel], None, {}) if start is None else eman2_start(src, name, h, sel, R0_all, start)
                from sfsc_refine.k_selection import kratchet as krm   # K0 and every later K by RELION, between the halves
                kr_ = krm.KRatchet(d / "kr", kr_args["every"], sel, out / name / "relion_work", R0_all, h, out / name / f"kr_sync_{folder}",
                                   P.shape[-1], log=lambda m: print(m, flush=True))
                if "--restart-best" in sys.argv:                # each pass continues from its best state
                    assert kr_args["every"] > 0, "--restart-best needs --k-update > 0"
                    kr_.restart_best = True
                if "--gpu-turns" in sys.argv:                   # the two halves of the pair take turns on the GPU
                    kr_.turn = krm.GpuTurn(out / name / f"kr_sync_{folder}" / "gpu.turn", log=lambda m: print(m, flush=True))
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
                    K0, j0, f0, ex0 = krm.gold_k0(out / name / f"k0ab_{skey}.json", out / name / f"k0ab_work_{skey}",
                                                   st_["A"], st_["B"], out / name / "relion_work", R0_all, P.shape[-1],
                                                   log=lambda m: print(m, flush=True))
                    kr_.set_initial(K0, j0, f0, ex0)
                else:
                    kr_.initial(R0h, tau0)
                R, info = run_half(P[sel], mask, R0h, d, cap, kr_, tau0)
                info.update(sinfo)
                info.update(**({} if not getattr(kr_, "restart_best", False) else dict(restart_best=True, restarts=kr_.restarts)))
                info.update(k_ratchet=dict(kr_args, **kr_.state()), K_end=int(kr_.K),
                            K_rule=f"Dynamic K: RELION on this machine, FSC between the halves, every {kr_args['every']} accepted steps "
                                   "and at every stop of the optimiser; K only rises, a rise cancels the stop")
                kr_.finish(R, np.load(d / "final_tau.npy"))     # the final poses for the other half's remaining checks
                np.save(d / "final_R.npy", np.asarray(R))
                np.save(d / "particle_index.npy", sel)
                np.save(d / "start_R.npy", R0h)
                if tau0 is not None:
                    np.save(d / "start_tau.npy", tau0)
                if name not in ("ribosome_unaligned", "ribosome_unaligned_flip2") and not name.startswith("ribosome_1400_"):   # started from the stored alignment
                    np.save(d / "final_R_rel_aligned.npy", np.einsum("nji,njk->nik", R0_all[sel], np.asarray(R)))
                from sfsc_refine.geometry import wedge_masks as mm
                info["half_angle_deg"] = mm.HALF_ANGLE_DEG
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
