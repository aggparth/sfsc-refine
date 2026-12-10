#!/usr/bin/env python3
"""Alignment of the real data sets (ribosome, GroEL and others) with the SFSC method plus per-particle shifts.

Each half of a set is aligned separately from the set's start poses. K = k_selection.cutoff.k_of(half, mask, R0) is the shell
before the half's own even/odd Fourier shell correlation (FSC) first drops below 0.143 (floor 5), unless K is given. Then
optimise.passes.passes runs (objective.gpu, or objective.fast; variant BUGS = ours, translation on, re-centred between passes, at most 3 passes) on
shells 1-K with a budget of --cap accepted steps (3000 by default; a run reaching it is flagged).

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
rotate(p_i, R_i) = rotate(a_i, Q_i^T R_i) in the pull convention). <folder> is "trans" or "trans_<tag>".

Starts other than the set's own start poses (--start-from, which needs --tag for its own output folder; start_tau.npy is saved):
  eman2_rc:N      the poses of iteration N of EMAN2 re-centred, same half (<start run>/<set>/<half>/eman2_rc_work/poses_NN.npy,
                  xf_NN.json), converted as pipelines.real_baselines.save_half converts EMAN2's final poses: R0_i = Q_i R_frame,i,
                  tau0 = EMAN2's shift (axes reversed, signs +) minus its mean (the scoring removes the mean too)
  relion:N|final  the poses of RELION iteration N (relion_work/run/run_itNNN_data.star; final: run_data.star) of the start run,
                  converted by relion_poses; RELION's halves (rlnRandomSubset) are the halves used here
  stored:<method> the final poses of another method stored in the start run (<set>/<half>/<method>/final_R.npy, final_tau.npy)
  eman2_rc:chosen, relion:chosen
                  the iteration picked by the newest start-choice run folder (start_choice.json) for this set, program and
                  alignment run; refused unless that run's check passed
The K rule is applied to the particles shifted once by their start shifts. Mean start shifts are removed (a common shift only
moves the map).

    python -m sfsc_refine.pipelines.real_data --init [--scratch=DIR]                       (prints RUN=<the run folder>)
    python -m sfsc_refine.pipelines.real_data --resume=RUN --set=ribosome_unaligned|ribosome_aligned|groel_label0|groel_label1|...
                          --halves=A|B [--cap=3000] [--code=gpu|stream|fast] [--data=DIR] [--K=N] [--tag=NAME]
                          [--start-from=SPEC [--start-run=RUN: where the start run is, default RUN]]
                          [--phase-null=S [--seed=N]: particles with random phases at shells >= S (noise control)]
                          [--step-scale=F] [--transform=linear|log]  (first rotation and shift steps times F; the shell
                                                                      transform of objective.fast; both need --code=fast)
                          [--prior=s_r_deg,s_t_vox,lam]              (pose prior around the start poses)
                          [--shift-shells=half|N] [--freeze-shifts-after-pass=k]  (shift switches)
                          [--k-update=N [--k-rule=evenodd|gold] [--k-saturate=3] [--k-stop=converged|count]
                           [--k0=rule|ab|evenodd] [--restart-best] [--gpu-turns]]  (K ratchet, below)
                          [--n=N --scratch=DIR: smoke tests only] [--allow-dirty]
--code=gpu (the default) needs --tag and no --step-scale; --code=stream is --code=gpu with the streamed objective. --K=N replaces
K by a given cutoff; the K from the rule is kept in the record.
K ratchet (--k-update, needs --code=gpu and --tag): K0 and every later K are measured by RELION (k_selection.kratchet) from the
current poses, and K only rises: K <- max(K, K_new). --k-update=N measures every N accepted steps (0: K0 only, never measured
again). --k-rule evenodd uses the half's own even/odd FSC; gold uses the A-vs-B FSC between the two halves, which exchange poses
through a sync folder (--gpu-turns makes the two halves take turns on the GPU). --k0 chooses K0: rule = by --k-rule at the start
poses, ab = once from both halves' start poses by A vs B (cached), evenodd = the half's own even/odd FSC at its start (the later
updates then follow --k-rule). --k-stop converged (default) never freezes K by a count, measures again at every stop of the
optimiser, and a rise cancels the stop; count freezes K after --k-saturate checks without a rise. --restart-best (gold rule,
--k-update > 0) lets each pass continue from its best state.
Output: results/<date>/<run>/<set>/<half>/<folder>/ per half as above.

Was: real_align.py.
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
FAST_VARIANT = dict(grad_fields="rotated", step_rule="grow", stop_rel=1e-6)   # switches of objective.fast (--code=fast, gpu)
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


def cutoff(Ph, mask, R0, K_given):
    """Returns (K, even/odd FSC curve, K by the rule). K is k_selection.cutoff.k_of (the half's own even/odd FSC at 0.143), or K_given when set;
    the even/odd FSC and the rule's K are returned either way."""
    from sfsc_refine.k_selection import cutoff as c1b
    K, f = c1b.k_of(Ph, mask, R0)
    return (int(K) if K_given is None else int(K_given)), f, int(K)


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


def start_choice(src, name, h, program):
    """(iteration, record entries) for the start 'chosen': the newest start-choice run folder (start_choice.json) that chose
    for this set, program and alignment run, refused unless its check passed; its pair pick, else this half's own pick ("each
    half its own"). The rule that makes the pick is described in relion.iterations."""
    from pathlib import Path
    from sfsc_refine.utils import paths as runs
    cand = []
    for p in runs.RESULTS_HOME.iterdir():
        f = p / "start_choice.json"
        if p.name.startswith("Run_start-choice_") and f.exists():
            J = json.load(open(f))
            if name in J and J[name]["program"] == program and J[name]["run"] == Path(src).name:
                cand.append((os.path.getmtime(f), p.name, J[name]))
    assert cand, f"no start_choice run has chosen a {program} start for {name} from {Path(src).name}"
    _, rn, J = max(cand)
    assert J["check"].get("pass") is True, f"{rn}: its check did not pass ({J['check']}); not started"
    it = J["chosen_iteration"] if J["chosen_iteration"] is not None else (J["chosen_per_half"] or {}).get(h)
    assert it is not None, f"{rn}: no {program} start for {name} half {h}; not started (the student decides)"
    return it, dict(start_choice=rn, start_rule=J["rule"], start_pick=("pair" if J["chosen_iteration"] is not None else "per half"),
                    start_window_A=J["range_A"], start_scoring_run=J["fsc_run"])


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
        extra = {}
        if it == "chosen":
            # the start-choice run's pick: the pair's iteration, else each half's own (see start_choice)
            it, extra = start_choice(src, name, h, "relion")
            it = str(it)
        star = src / name / "relion_work" / "run" / ("run_data.star" if it == "final" else f"run_it{int(it):03d}_data.star")
        R_, tau, px = relion_poses(star, Q, sel, {"A": 1, "B": 2}[h])
        m = tau.mean(0)
        return R_, tau - m, dict(start_from=spec, start_iteration=it, start_run=str(src), start_star=str(star.relative_to(src)), relion_pixel_size_A=px, **extra,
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
    extra = {}
    if it == "chosen":
        # the start-choice run's pick (see start_choice)
        it, extra = start_choice(src, name, h, "eman2_rc")
        extra["start_iteration"] = it                     # (the RELION branch records start_iteration itself)
    it = int(it)
    full = np.asarray(json.load(open(src / name / h / tag / "record.json"))["particle_index_within_cluster"])
    assert np.array_equal(full[:len(sel)], sel), "EMAN2's half holds other particles"
    d = src / name / h / f"{tag}_work"
    Rf = np.load(d / f"poses_{it:02d}.npy")[:len(sel)]
    _, t = eb.poses_from(d / f"xf_{it:02d}.json", len(full))
    tau = np.asarray(t, dtype=np.float64)[:len(sel), ::-1]       # EMAN2's shift: axes reversed, signs + (see pipelines.real_baselines)
    m = tau.mean(0)
    return np.einsum("nij,njk->nik", Q[sel], Rf), tau - m, dict(start_from=spec, start_run=str(src), start_shift_mean_removed_vox=[float(x) for x in m],
                                                                start_shift_median_vox=float(np.median(np.linalg.norm(tau - m, axis=1))), **extra)


@contextlib.contextmanager
def scaled_first_step(scale):
    """The first rotation step ALPHA0 and the first shift step ALPHA_T0 of objective.fast times `scale` for the runs inside the
    block. The module value ALPHA0 is set and restored, and sf.run is wrapped so that alpha_t0 (a default argument, bound when the
    function was defined) is passed as ALPHA_T0 * scale."""
    from sfsc_refine.objective import fast as sf
    if scale == 1.0:
        yield
        return
    a0, run0 = sf.ALPHA0, sf.run

    def run(*a, **k):
        k.setdefault("alpha_t0", sf.ALPHA_T0 * scale)
        return run0(*a, **k)
    sf.ALPHA0, sf.run = a0 * scale, run
    try:
        yield
    finally:
        sf.ALPHA0, sf.run = a0, run0


def run_half(Ph, mask, R0, d, cap, K_given=None, tau0=None, code="gpu", step_scale=1.0, transform=None, prior=None, shift_ctl=None, shell_w=None, k_update=None):
    from sfsc_refine.optimise import trans_align as ta
    Pk = Ph if tau0 is None else ta.shift_volumes(Ph, np.einsum("nij,nj->ni", R0, tau0))   # the K rule on the start map with its shifts
    K, f, K_rule = cutoff(Pk, mask, R0, K_given)
    assert (step_scale == 1.0 and transform is None) or code == "fast", "--step-scale and --transform need --code=fast"
    assert code in ("fast", "gpu"), code
    if code in ("fast", "gpu"):                          # objective.fast with the FAST_VARIANT switches, no crop; or objective.gpu
        from sfsc_refine.optimise import passes as tf
        variant = FAST_VARIANT if transform is None else dict(FAST_VARIANT, transform=transform)   # shell transform: sfsc | linear | log
        with scaled_first_step(step_scale):
            sc_ = None if not shift_ctl else dict(shift_ctl, shells=(("half" if code == "gpu" else int(K) // 2)    # gpu / stream
                                                                     if shift_ctl.get("shells") == "half" else shift_ctl.get("shells")))  # follow K
            sc_ = None if not sc_ else {k: v for k, v in sc_.items() if v is not None}
            R, tau, info = tf.passes(Ph, mask, R0, tau0, str(d), int(K), cap=cap, max_passes=3, recenter=True, variant=variant, prior=prior,
                                     shift_ctl=sc_, code=("stream" if (code == "gpu" and STREAM) else code), shell_w=shell_w,
                                     k_update=k_update)
        np.save(d / "final_tau.npy", tau)
        return R, dict(K=int(K), K_own_rule=K_rule, K_given=K_given, fsc_start=[float(x) for x in f], cap=cap, first_step_scale=step_scale, variant_switches=variant, prior=prior, shift_ctl=shift_ctl, soft=None,
                       accepted=int(sum(p["accepted"] for p in info)), passes=info, evaluations=int(sum(p["evaluations"] for p in info)),
                       sfsc_start=float(info[0]["J_start"]), sfsc_end=float(info[-1]["J_end"]), hit_cap=bool(any(p["accepted"] >= cap for p in info)),
                       variant="ours (C1 + C2) + shifts, re-centred; sfsc_fast " + str(variant) + ("" if step_scale == 1.0 else f"; first steps x {step_scale}"),
                       code=f"trans_fast.passes ({('sfsc_stream' if STREAM else 'sfsc_gpu') if code == 'gpu' else 'sfsc_fast'}.run), from the set's start poses "
                            f"(real_align.py --code={'stream' if (code == 'gpu' and STREAM) else code})")


def phase_null(P, s0, seed):
    """Each particle with random phases at shells >= s0, amplitudes kept (noise control; Chen et al. 2013, Ultramicroscopy
    135:24-35): the phases of an independent real Gaussian noise volume per particle (seed + particle
    index), so the particle stays real; shells by radius in voxels of the unshifted FFT grid, rounded."""
    D = P.shape[-1]
    g = np.fft.fftfreq(D) * D
    S = np.rint(np.sqrt(sum(a ** 2 for a in np.meshgrid(g, g, g, indexing="ij"))))
    out = np.empty_like(P)
    for i, p in enumerate(P):
        F = np.fft.fftn(p)
        Nf = np.fft.fftn(np.random.default_rng(seed + i).standard_normal(p.shape))
        out[i] = np.real(np.fft.ifftn(np.where(S >= s0, np.abs(F) * Nf / np.maximum(np.abs(Nf), 1e-30), F)))
    return out


def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    from sfsc_refine.utils import run_folder as B
    from sfsc_refine.pipelines import simulated_eman2 as fca
    from sfsc_refine.utils import provenance as provenance
    from sfsc_refine.utils import paths as runs
    from pathlib import Path
    args = dict(a.lstrip("-").split("=", 1) for a in sys.argv[1:] if "=" in a)
    scratch = args.get("scratch")
    provenance.require_clean_tree("--allow-dirty" in sys.argv or scratch is not None)
    prov_files = [config.package_file(__file__), "data_prep/ribosome.py", "optimise/trans_align.py", "objective/reference.py",
                  "k_selection/cutoff.py", "objective/shell_sfsc.py"]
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
    removed = sorted({"method", "sym", "sym-axis", "sym-noise", "soft"} & set(args))
    assert not removed, f"options not in this package (only ours + shifts, no symmetry, no soft poses): {removed}"
    method = "trans"                                            # ours + shifts; the output folder is trans[_<tag>]
    code = args.get("code", "gpu")                              # gpu | stream | fast
    if code == "stream":                                        # the GPU path with the streamed objective
        global STREAM
        STREAM, code = True, "gpu"
    assert code in ("fast", "gpu"), f"--code={code}: gpu, stream or fast"
    assert code != "gpu" or ("tag" in args and "step-scale" not in args), "--code=gpu needs --tag and no --step-scale"
    K_given = int(args["K"]) if "K" in args else None       
    folder = method + (f"_{args['tag']}" if "tag" in args else "")
    start = args.get("start-from")                              # ours from another method's poses (see eman2_start)
    assert start is None or "tag" in args, "--start-from needs --tag (its own output folder)"
    assert not ("step-scale" in args or "transform" in args) or "tag" in args, "--step-scale / --transform need --tag (their own output folder)"
    prior = None
    if "prior" in args:                                         # the pose prior, --prior=s_r_deg,s_t_vox,lam (needs --tag)
        a_, b_, c_ = (float(x) for x in args["prior"].split(","))
        assert "tag" in args and code in ("fast", "gpu"), "--prior needs --tag and --code=fast|gpu|stream"
        prior = dict(s_r_deg=a_, s_t_vox=b_, lam=c_)
    shift_ctl = {}                                              # --shift-shells=half|N, --freeze-shifts-after-pass=k
    if "shift-shells" in args:
        shift_ctl["shells"] = "half" if args["shift-shells"] == "half" else int(args["shift-shells"])
    if "freeze-shifts-after-pass" in args:
        shift_ctl["freeze_after_pass"] = int(args["freeze-shifts-after-pass"])
    shift_ctl = shift_ctl or None
    assert shift_ctl is None or ("tag" in args and code in ("fast", "gpu")), "shift switches need --tag and --code=fast|gpu|stream"
    src = None if start is None else (out if "start-run" not in args else runs.RESULTS_HOME / args["start-run"])
    kr_args = None                                              # the K ratchet, --k-update=N [--k-rule=evenodd|gold] [--k-saturate=3]
    if "k-update" in args:
        assert code == "gpu" and "tag" in args, "--k-update needs --code=gpu and --tag"
        kr_args = dict(every=int(args["k-update"]), rule=args.get("k-rule", "evenodd"), saturate=int(args.get("k-saturate", 3)),
                       stop=args.get("k-stop", "converged"),     # "converged" (default) or "count"
                       k0=args.get("k0", "rule"))                 # "ab" = K0 from RELION's A-vs-B FSC at both starts
        # --k-update=0: K0 by the rule, never measured again
        assert kr_args["rule"] in ("evenodd", "gold"), kr_args
        assert kr_args["k0"] in ("rule", "ab", "evenodd"), kr_args   # "evenodd" = each half's own K0 from RELION's even/odd FSC
    pnull = int(args["phase-null"]) if "phase-null" in args else None   # noise control
    pseed = int(args.get("seed", 20261106))
    assert pnull is None or "tag" in args, "--phase-null needs --tag (its own output folder)"
    assert n_half is None or scratch is not None, "--n is for smoke tests only"
    with open(logs / f"real-align_{name}_{'-'.join(want)}.log", "a", encoding="utf-8") as lf:
        tee = B._Tee(lf, sys.__stdout__)
        with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
            P, mask, R0_all, man = load(name, args.get("data"))
            if pnull is not None:
                P = phase_null(P, pnull, pseed)
                print(f"[{name}] phases randomised at shells >= {pnull} (seed {pseed} + particle index); amplitudes kept", flush=True)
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
                print(f"[{key}] {len(sel)} particles, start {time.strftime('%H:%M')}", flush=True)
                t0 = time.time()
                R0h, tau0, sinfo = (R0_all[sel], None, {}) if start is None else eman2_start(src, name, h, sel, R0_all, start)
                kr_ = None
                if kr_args is not None:                         # K0 and every later K by RELION
                    from sfsc_refine.k_selection import kratchet as krm
                    kr_ = krm.KRatchet(d / "kr", kr_args["rule"], kr_args["every"], kr_args["saturate"], P[sel], sel, out / name / "relion_work",
                                       R0_all, h, sync=(out / name / f"kr_sync_{folder}") if kr_args["rule"] == "gold" else None,
                                       log=lambda m: print(m, flush=True), stop=kr_args["stop"],
                                       memory_parts=pnull is not None)     # RELION's own particle files unless phase-nulled
                    if "--restart-best" in sys.argv:            # each pass continues from its best state
                        assert kr_args["rule"] == "gold" and kr_args["every"] > 0, "--restart-best needs Dynamic K between halves"
                        kr_.restart_best = True
                    if "--gpu-turns" in sys.argv:               # the two halves of the pair take turns on the GPU
                        assert kr_args["rule"] == "gold", "--gpu-turns is for the A-vs-B (gold) rule"
                        kr_.turn = krm.GpuTurn(out / name / f"kr_sync_{folder}" / "gpu.turn", log=lambda m: print(m, flush=True))
                    if kr_args["k0"] == "ab":                   # K0 once from both halves' start poses (A vs B), cached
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
                        skey = (start or "stored").replace(":", "_") + ("" if pnull is None else f"_pnull{pnull}") + ("" if n_half is None else f"_n{n_half}")
                        K0, j0, f0, ex0 = krm.gold_k0(out / name / f"k0ab_{skey}.json", out / name / f"k0ab_work_{skey}", lambda i: P[i],
                                                       st_["A"], st_["B"], out / name / "relion_work", R0_all, P.shape[-1],
                                                       log=lambda m: print(m, flush=True), memory_parts=pnull is not None)
                        kr_.set_initial(K0, j0, f0, ex0)
                    elif kr_args["k0"] == "evenodd":            # K0 = this half's own K from RELION's even/odd FSC at its start;
                        rule_ = kr_.rule                         # every FSC by RELION;
                        kr_.rule = "evenodd"                     # the updates then follow --k-rule (combined: max(own K, the shared A-vs-B K))
                        K0 = kr_.initial(R0h, tau0)
                        kr_.rule = rule_
                        kr_.history[0]["k0_rule"] = "own half, RELION even/odd at the start"
                    else:
                        K0 = kr_.initial(R0h, tau0)
                if kr_ is not None:                             # ours, K from RELION, ratcheted
                    R, info = run_half(P[sel], mask, R0h, d, cap, K0, tau0, code="gpu", prior=prior, shift_ctl=shift_ctl, k_update=kr_)
                else:
                    R, info = run_half(P[sel], mask, R0h, d, cap, K_given, tau0, code=code, step_scale=float(args.get("step-scale", 1.0)),
                                       transform=args.get("transform"), prior=prior, shift_ctl=shift_ctl)
                info.update(sinfo)
                if kr_ is not None:                             # the ratchet's record; the final poses for the other half (gold)
                    info.update(**({} if not getattr(kr_, "restart_best", False) else dict(restart_best=True, restarts=kr_.restarts)))
                    info.update(k_ratchet=dict(kr_args, **kr_.state()), K_end=int(kr_.K),
                                K_rule=f"RELION on this machine, {kr_args['rule']} FSC, ratchet every {kr_args['every']} accepted steps, "
                                       + (f"frozen after {kr_args['saturate']} checks without a rise" if kr_args["stop"] == "count" else
                                          "never frozen by a count; measured again at every stop of the optimiser, a rise cancels the stop"))
                    kr_.finish(R, np.load(d / "final_tau.npy"))
                if pnull is not None:
                    info.update(phase_null_from_shell=pnull, phase_null_seed=pseed)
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
                print(f"[{key}] done in {r['wall_minutes']:.1f} min: K {info['K']}, accepted {info['accepted']}, passes {len(info['passes']) or 'none (one run)'}"
                      + (", HIT THE CAP" if info["hit_cap"] else ""), flush=True)
                import cupy as cp
                cp.get_default_memory_pool().free_all_blocks()
    print(f"output -> {out}")


if __name__ == "__main__":
    main()
