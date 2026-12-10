#!/usr/bin/env python3
"""Standard FSC scoring of poses with RELION's own tools.

Each method's poses become a RELION particle file for the very particles and 3D CTF (contrast transfer function; here the wedge)
volumes RELION refined with; relion_reconstruct (--3d_rot --ctf, no regularisation) builds each half map; relion_postprocess
(--force_mask, phase randomisation, --interpolate) gives the gold-standard FSC (Fourier shell correlation). Everything RELION
does runs on the RELION machine (settings `relion_host`, `relion_runs`, `relion_env`; CPU only; at most CORE_LIMIT = 48 cores;
watchdog at 80 GB available), or on this machine under `relion_local_runs` when the setting relion_score_local is 1 or `relion_host` is unset
(the same phase scripts: ssh becomes a local shell, scp a local copy).

Units      cone10_loc10 c0-c4 (simulated, 90^3 at 4 A, one shared wedge) and ribosome_aligned, ribosome_unaligned,
           ribosome_1400_n1400 (binned, 60^3 at 5.24 A; per-particle wedge volumes or one wedge): the profile 'default'
           (`PROFILES`). RELION's box is our odd box minus its last plane on each axis, so the centre index is the same
           (D // 2 of the even box = (D - 1) / 2 of ours).
Poses      real: <align run>/<set>/<half>/<method>/final_R.npy, final_tau.npy (start: the set's start_R.npy, tau 0);
           simulated: the set's align runs (true poses from TRUE_RUN or the set's own true-pose run; EMAN2's translations by
           `optimise.trans_align.eman2_shifts`, frame "fixed").
           tau is taken about the half's mean (the gauge).
Convert    the exact inverse of the import (`pipelines.real_baselines.run_relion` / `relion.baseline`): R_frame = Q^T R (Q = the
           set's start_R, the frame RELION's particles are stored in; identity for the simulated, unaligned and 1400 sets),
           M = P R_frame P, (rot, tilt, psi) = relion_angles(M), (oz, oy, ox) = px R_frame t
Register   pass 1 reconstructs from the poses as they are. The two half maps of every method are then registered on the
           RELION maps themselves (`fsc.averages.register`: rotation search, shift, refinement; at most K_REG = 20 shells): B
           onto A, then the full map onto the unit's reference (real: RELION's start map of ribosome_aligned, the pre-aligned set
           at its stored poses; simulated: the protein's true map). A map move (H, s) (`fsc.averages.move`: out(x) = V(H(x - s)))
           is folded into the poses, R' = R H, t' = H^T t + s, and pass 2 reconstructs again. Pass MAX_PASS = 2 is final: its
           residual registration is recorded as the precision of the registration (about 0.2-0.4 deg; a 0.1 deg bar is never
           reached).
Mask       one per unit, the same for every method. Real: the mean of all methods' full maps of the last pass (protein made
           positive, SIGN), low-passed to 30 A (raised cosine, 2 shells), Otsu threshold inside the soft sphere; simulated: the
           protein's true map, same rule (no method's map involved). relion_mask_create --lowpass 30 --ini_threshold T
           --extend_inimask 3 --width_soft_edge 6. A second mask: a sphere (--denovo, radius 0.40 N, soft edge 0.08 N, as
           `fsc.halfmap.soft_sphere`). Unmasked curves come from postprocess itself. Profiles with masks=("sphere",) use the
           sphere mask only.

    python -m sfsc_refine.relion.score export --sets=a,b [--pass=1] [--resume=RUN] [--profile=NAME]   pass-N particle files
    python -m sfsc_refine.relion.score remote --resume=RUN --phase=recon1|recon2|...|post|postfix|postfixR [--start]
                                                                  script, copy, (start, detached)
      (postfixR: the molfix postprocess again with --randomize_at_A RAND_A, into pp/<method>_molfixR20/)
    python -m sfsc_refine.relion.score fetch  --resume=RUN --phase=...      copy back the outputs of a finished phase
    python -m sfsc_refine.relion.score check  --resume=RUN --pass=N         registrations of pass N; mask inputs after the last
    python -m sfsc_refine.relion.score maskfix --resume=RUN --units=u1,u2   molecular mask of simulated units, protein made
    positive
    (--scratch=DIR anywhere: a smoke run outside results/)
    export --pass=1 --reuse=auto|RUN|off: score only the arms not scored before. After the pass-1 export of every
      arm, an arm is reused when an earlier run of the same profile has its sphere FSC and the pass-1 star files it scored
      (stars1/<arm>_A/B.star, in the run that first scored it) are byte-identical to this export; reused arms are dropped
      from poses.json (so no later phase touches them) and listed in reuse.json; 'relion' is always scored again (its curve
      must equal the earlier run's). The earlier run's relion_score_summary.json holds each unit's arms with their sphere FSC.
      auto = per unit, the newest run of the profile whose summary has the unit's 'relion'.
Output: results/<date>/Run_relion-score_<stamp>/  <unit>/stars/, maps/, pp/; poses.json, check<N>.json
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
from pathlib import Path
from sfsc_refine import config
from sfsc_refine import naming
from sfsc_refine.utils.errors import CommandFailed, UserError, program

HOST = config.get("relion_host")
RROOT = config.get("relion_runs")        # on the RELION machine, relative to its home
ENV = config.get("relion_env")
SIGN = -1.0                               # protein is dark in the ribosome data
K_REG = 20
MAX_PASS = 2                   # pass 2 is final (registration precision ~0.2-0.4 deg; a 0.1 deg bar never ends)
EXTEND, SOFT = 3, 6
LOWPASS_A = 30.0
TRUE_RUN = "Run_five-cluster-true-poses_2026-10-25_12pm"
CORE_LIMIT = 48                           # the scripts start when the 1-min load average leaves room for their processes
# relion_score_local = 1 (or no `relion_host` setting) runs the same phase scripts on this machine, under the `relion_local_runs`
# folder of the home folder: ssh becomes a local shell, scp a local copy; the scripts, the load gate and the memory watchdog are
# unchanged.
LOCAL = config.get("relion_score_local") == "1" or not HOST    # no RELION machine set: this machine
if LOCAL:
    RROOT = config.get("relion_local_runs")
    ENV = "/dev/null"
    HOST = "local"
RAND_A = 20.0                             # phase postfixR: one phase-randomisation start (A) for every method

SETS = {
    "cone10_loc10": dict(kind="sim", clusters=(0, 1, 2, 3, 4), align="Run_five-cluster-align_2026-10-25_12pm",
                         relion_run="Run_relion-align_2026-10-30_9am", methods=("truth", "eman2", "relion", "trans", "bugs")),
    "ribosome_aligned": dict(kind="real", align="Run_real-align_2026-11-04_5pm",
                             methods=("start", "relion", "eman2_rc", "trans_e2start", "trans_relstart", "trans_e2final", "trans_relfinal")),
    "ribosome_unaligned": dict(kind="real", align="Run_real-align_2026-11-04_5pm",
                               methods=("start", "relion", "eman2_rc", "trans", "trans_e2start", "trans_relstart")),
    "ribosome_1400_n1400": dict(kind="real", align="Run_real-align_2026-11-08_4pm",
                                methods=("start", "relion", "eman2_rc", "trans_e2rule", "trans_relstart")),
}
REMOTE_INPUTS = {"ribosome_1400_n1400": "r1400_2026-11-08/ribosome_1400_n1400/relion_work",   # already on the RELION machine
                 "ribosome_1400_n500": "r1400_2026-11-08/ribosome_1400_n500/relion_work",
                 "ribosome_1400_n1000": "r1400_2026-11-08/ribosome_1400_n1000/relion_work",
                 "ribosome_aligned_flip2": "flip2_2026-11-15/ribosome_aligned_flip2/relion_work"}


def set_optics_px(optics, px):
    """The optics block with rlnImagePixelSize set to px (profile 'groel')."""
    L = optics.splitlines()
    names = [x.split()[0] for x in L if x.startswith("_rln")]
    k = names.index("_rlnImagePixelSize")
    out = []
    for x in L:
        t = x.split()
        if len(t) == len(names) and not x.startswith(("_", "#", "loop_", "data_")):
            t[k] = f"{px:g}"
            x = " ".join(t)
        out.append(x)
    return "\n".join(out) + "\n"


# Scoring profiles: named sets of units and methods. The research project's further profiles (iteration-by-iteration scores, the
# K study, GroEL at its measured pixel size, ...) are kept in that project's own scoring script.
PROFILES = {"default": lambda: dict(SETS)}
# The ribosome sets start from the registrations `fsc.averages` stored for each
# method (B onto A, then onto the reference), so pass 1 is usually the last; 10 loc 10 has no stored transforms and gets pass 2.
SCORE_RUNS = {
    "ribosome_aligned": dict(start="Run_real-score_2026-11-09_7pm", relion="Run_real-score_2026-11-07_10am",
                             eman2_rc="Run_real-score_2026-11-05_2pm", trans_e2start="Run_real-score_2026-11-06_10am",
                             trans_relstart="Run_real-score_2026-11-09_7pm", trans_e2final="Run_real-score_2026-11-09_2am_b",
                             trans_relfinal="Run_real-score_2026-11-09_2am_b"),
    "ribosome_unaligned": dict(start="Run_real-score_2026-11-09_7pm", relion="Run_real-score_2026-11-07_10am",
                               eman2_rc="Run_real-score_2026-11-05_2pm", trans="Run_real-score_2026-11-05_2pm",
                               trans_e2start="Run_real-score_2026-11-06_10am", trans_relstart="Run_real-score_2026-11-09_7pm"),
    "ribosome_1400_n1400": dict(start="Run_real-score_2026-11-12_4am", relion="Run_real-score_2026-11-12_4am",
                                eman2_rc="Run_real-score_2026-11-12_4am", trans_e2rule="Run_real-score_2026-11-12_4am",
                                trans_relstart="Run_real-score_2026-11-12_4am"),
}


def stored_steps(s, m):
    """{half: [moves]} from the stored-registration run's real_score.json: A onto the reference; B onto A, then onto the
        reference."""
    e = json.load(open(run_dir(SCORE_RUNS[s][m]) / "real_score.json"))[s][m]
    b, r = e["registration_B_onto_A"], e["registration_onto_reference"]
    st = lambda g: dict(H=g["H"], s=g["s"])
    return {"A": [st(r)], "B": [st(b), st(r)]}
TEST_UNITS = ("ribosome_aligned", "cone10_loc10_c0")                  # units whose RELION-own maps are post-processed (check)


def run_dir(name):
    from sfsc_refine.utils import paths as runs
    p = Path(name)
    if p.is_absolute():
        return p
    hits = sorted(Path(runs.RESULTS_HOME).glob(f"*/{name}"))
    if not hits:
        raise SystemExit(f"run folder {name} not found")
    return hits[-1]


def units(sets):
    """[(unit name, set, cluster or None)]."""
    out = []
    for s in sets:
        if SETS[s]["kind"] == "sim":
            out += [(f"{s}_c{c}", s, c) for c in SETS[s]["clusters"]]
        else:
            out.append((s, s, None))
    return out


def relion_work(s, c):
    """The local folder RELION refined in (particles.star, parts/, masks/ or wedge.mrc)."""
    if SETS[s]["kind"] == "sim":
        return run_dir(SETS[s]["relion_run"]) / f"c{c}" / "relion_average"
    return run_dir(SETS[s]["align"]) / s / "relion_work"


def read_particles_star(f):
    """(optics block text, {particle index: (rlnImageName, rlnCtfImage)}, pixel size, box)."""
    from sfsc_refine.relion import baseline as ral
    txt = open(f).read()
    optics = txt[txt.index("data_optics"):txt.index("data_particles")].rstrip() + "\n"
    opt = ral.read_star_block(f, "optics")[0]
    rows = {int(r["rlnImageName"].split("/p")[-1].split(".")[0]): (r["rlnImageName"], r["rlnCtfImage"])
            for r in ral.read_star_block(f, "particles")}
    return optics, rows, float(opt["rlnImagePixelSize"]), int(opt["rlnImageSize"])


# ---------------------------------------------------------------------------------------------------------------- the maths

def compose(R, t, H, s):
    """Poses after the map move (H, s), out(x) = V(H (x - s)): R' = R H, t' = H^T t + s."""
    H, s = np.asarray(H, dtype=np.float64), np.asarray(s, dtype=np.float64)
    return np.einsum("nij,jk->nik", R, H), t @ H + s          # (H^T t_i) for each row t_i is t_i @ H


def to_relion(R_frame, t, px):
    """(n, 6): rot, tilt, psi (deg), origin x, y, z (A): the inverse of `relion.baseline.ours_from_relion`."""
    from sfsc_refine.relion import baseline as ral
    P = ral.P_REV
    out = []
    for Rf, ti in zip(R_frame, t):
        M = P @ Rf @ P
        rot, tilt, psi = ral.relion_angles(M)
        oz, oy, ox = px * (Rf @ ti)
        out.append((rot, tilt, psi, ox, oy, oz))
    return np.array(out)


def from_relion(rows6, px):
    """The import (`relion.baseline.ours_from_relion` at RELION's pixel size): (R_frame, t)."""
    from sfsc_refine.relion import baseline as ral
    old, ral.APIX = ral.APIX, px
    try:
        RT = [ral.ours_from_relion(*r) for r in rows6]
    finally:
        ral.APIX = old
    return np.array([a for a, _ in RT]), np.array([b for _, b in RT])


def otsu(x, bins=256):
    h, e = np.histogram(x, bins=bins)
    c = 0.5 * (e[1:] + e[:-1])
    w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1); m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def to_odd(v):
    """RELION's even box -> ours: one zero plane appended on each axis (the centre index stays)."""
    return np.pad(np.asarray(v, dtype=np.float64), ((0, 1), (0, 1), (0, 1)))


# ------------------------------------------------------------------------------------------------------------------- poses

_AGREE = {}


def agree_mask(s, h):
    """Boolean mask over half h's particles (RELION's particle_index order), profile 'agree': True where every keep_by arm's final
    rotation lies within keep_within_deg of RELION's final rotation, after removing one global rotation per arm
    (`relion.pose_frames.frame`: robust chordal fit, the better of left / right)."""
    if (s, h) not in _AGREE:
        from sfsc_refine.relion import pose_frames as npc
        run = run_dir(SETS[s]["align"])
        rel = naming.find_arm(run, s, h, "relion")
        idx, Rr = np.load(rel / "particle_index.npy"), np.load(rel / "final_R.npy")
        keep = np.ones(len(idx), dtype=bool)
        for m in SETS[s]["keep_by"]:
            d = naming.find_arm(run, s, h, m)
            if not np.array_equal(np.load(d / "particle_index.npy"), idx):
                raise UserError(f"{s} half {h}: {m}'s particles are not this half's (another split)")
            keep &= npc.frame(np.load(d / "final_R.npy"), Rr)[2] < SETS[s]["keep_within_deg"]
        _AGREE[(s, h)] = keep
    return _AGREE[(s, h)]


def nested_poses(s, src, al, h, idx, m):
    """(R, tau) of method m's final poses in the run on the larger set src, for this set's particles idx (half h), profile
        'nested'.
    Particles are matched by their 1400-set rank (manifest 'particles'); the subsets are nested and keep each particle's
    half, so every particle is found in the same half of src (a KeyError otherwise). Both sets' start_R are the identity (asserted),
    so R needs no change of frame; tau is taken about the half's mean by the caller, as for every method."""
    from sfsc_refine.pipelines import real_data as ra
    man_t = json.load(open(Path(ra.SETS[s]) / "manifest.json"))["particles"]
    man_s = json.load(open(Path(ra.SETS[src]) / "manifest.json"))["particles"]
    for x in (s, src):
        if not np.allclose(np.load(Path(ra.SETS[x]) / "start_R.npy"), np.eye(3)):
            raise UserError(f"{x}: start poses are not the identity; this score assumes they are")
    d = naming.find_arm(al, src, h, m)
    where = {int(man_s[int(j)]): k for k, j in enumerate(np.load(d / "particle_index.npy"))}
    k = np.array([where[int(man_t[int(i)])] for i in idx])
    return np.load(d / "final_R.npy")[k], np.load(d / "final_tau.npy")[k]


def poses(s, c, m):
    """{half: (particle index, R (relative to the loaded particles), tau about the half's mean)}."""
    if SETS[s]["kind"] == "real":
        from sfsc_refine.pipelines import real_data as ra
        al_run = run_dir(SETS[s]["align"])
        al = al_run / s                                               # the set's run-level folder (relion_work)
        Q = np.load(Path(ra.SETS[s]) / "start_R.npy")
        ref_m = SETS[s].get("ref") or next(x for x in SETS[s]["methods"] if x != "start")
        runs_ = SETS[s].get("runs", {})                               # a method's own align run (profile 'doc')
        alias = SETS[s].get("alias", {})                              # {method: (sister set, arm)}, an arm read
        # (run, (set, arm)) of method m and of the reference method: an alias reads a set with the same particles and halves
        alm = run_dir(runs_.get(m, SETS[s]["align"])), alias.get(m, (s, m))
        alr = run_dir(runs_.get(ref_m, SETS[s]["align"])), alias.get(ref_m, (s, ref_m))
        out = {}
        for h in "AB":
            idx = np.load(naming.find_arm(alr[0], alr[1][0], h, alr[1][1]) / "particle_index.npy")
            if m == "start":
                R, tau = Q[idx], np.zeros((len(idx), 3))
            elif m.split("_", 1)[0] in SETS[s].get("nested_from", {}):   # profile 'nested': a larger set's poses
                pre, base_m = m.split("_", 1)
                R, tau = nested_poses(s, SETS[s]["nested_from"][pre], run_dir(SETS[s]["align"]), h, idx, base_m)
            elif m.endswith("_start"):                                # ours' own start poses (profile 'iter')
                d = naming.find_arm(al_run, s, h, m[:-len("_start")])
                if not np.array_equal(np.load(d / "particle_index.npy"), idx):
                    raise UserError(f"{s} half {h}: {m}'s particles are not this half's (another split)")
                R, tau = np.load(d / "start_R.npy"), np.load(d / "start_tau.npy")
            elif m.startswith("relit"):                               # RELION's iteration k, as relion_iter_fsc.one_iteration
                R, tau, _ = ra.relion_poses(al / "relion_work" / "run" / f"run_it{int(m[5:]):03d}_data.star", Q, idx, {"A": 1, "B": 2}[h])
            elif m.startswith("e2it"):                                # EMAN2's iteration k, as eman2_iter_fsc.one_iteration
                from sfsc_refine.eman2 import commands as eb
                k = int(m[4:])
                d = naming.find_arm(al_run, s, h, "eman2_rc_work")
                _, t = eb.poses_from(d / f"xf_{k:02d}.json", len(idx))
                R = np.einsum("nij,njk->nik", Q[idx], np.load(d / f"poses_{k:02d}.npy"))
                tau = np.asarray(t, dtype=np.float64)[:, ::-1]
            else:
                d = naming.find_arm(alm[0], alm[1][0], h, alm[1][1])
                if not np.array_equal(np.load(d / "particle_index.npy"), idx):
                    raise UserError(f"{s} half {h}: {m}'s particles are not this half's (another split)")
                R, tau = np.load(d / "final_R.npy"), np.load(d / "final_tau.npy")
            if SETS[s].get("keep_within_deg") is not None:                # profile 'agree': the common subset
                k = agree_mask(s, h)
                idx, R, tau = idx[k], R[k], tau[k]
            out[h] = (idx, R, tau - tau.mean(0))
        return out, Q
    from sfsc_refine.pipelines import simulated_eman2 as fca
    import json as _j
    true = run_dir(SETS[s].get("true", TRUE_RUN))                   # a set's own true-pose run (profile 'doc')
    Rt = np.concatenate([np.load(true / f"true_R_{s}_c{c}_g{g}.npy")[:100] for g in range(5)])
    Tt = np.concatenate([np.load(true / f"true_tau_{s}_c{c}_g{g}.npy")[:100] for g in range(5)])
    runs_ = SETS[s].get("runs", {})                                   # a method's own align run (profile 'doc')
    ref_m = SETS[s].get("ref", "trans")                                # the method whose record gives the halves' particles
    base_m = m[:-len("_start")] if m.endswith("_start") else m     # <method>_start = ours' start poses
    al = run_dir(runs_.get(base_m, SETS[s]["align"]))
    alr_run = runs_.get(ref_m, SETS[s]["align"])
    rr = run_dir(SETS[s]["relion_run"])
    out = {}
    for h in "AB":
        src = rr if m == "relion" else al
        ref = (naming.find_arm(rr, f"c{c}", h, "relion") if m == "relion"
               else naming.find_arm(run_dir(alr_run), f"c{c}", h, ref_m, must_exist=False))
        idx = np.load(ref / "particle_index.npy") if (ref / "particle_index.npy").exists() else None
        if idx is None:
            rec = _j.load(open(run_dir(alr_run) / "align.json"))[f"c{c}/{h}/{ref_m}"]
            idx = np.array(rec["particle_index_within_cluster"])
        if m == "truth":
            R, tau = Rt[idx], Tt[idx]
        elif m == "start":                                            # the common start, identity and no shift
            R, tau = np.tile(np.eye(3), (len(idx), 1, 1)), np.zeros((len(idx), 3))
        elif m.startswith("relit"):                                   # RELION's iteration k (`relion.iterations.relion_poses`)
            from sfsc_refine.relion import iterations as fci
            R, tau = fci.relion_poses(run_dir(SETS[s]["relion_run"]), c, h, int(m[5:]), idx)
        elif m.startswith("e2it"):                                    # EMAN2's iteration k (fixed shift convention, truth-free)
            from sfsc_refine.relion import iterations as fci
            R, tau = fci.eman2_poses(run_dir(SETS[s]["align"]), c, h, int(m[4:]), len(idx))
        elif m.endswith("_start"):                                    # start_R / start_tau saved by `pipelines.simulated`
            d = naming.find_arm(al, f"c{c}", h, base_m)
            if (d / "particle_index.npy").exists():
                if not np.array_equal(np.load(d / "particle_index.npy"), idx):
                    raise UserError(f"{s} c{c} half {h}: {m}'s particles are not this half's (another split)")
            R, tau = np.load(d / "start_R.npy"), np.load(d / "start_tau.npy")
        else:
            d = naming.find_arm(src, f"c{c}", h, m)
            R = np.load(d / "final_R.npy")
            if (d / "final_tau.npy").exists():
                tau = np.load(d / "final_tau.npy")
            elif m == "eman2":
                from sfsc_refine.eman2 import commands as eb
                from sfsc_refine.optimise import trans_align as ta
                a = _j.load(open(run_dir(SETS[s]["align"]) / "align.json"))[f"c{c}/{h}/eman2"]
                t = np.load(d / "final_t.npy") if (d / "final_t.npy").exists() else eb.poses_from(d / f"xf_{a['iterations']:02d}.json", len(idx))[1]
                tau, _ = ta.eman2_shifts(R, np.asarray(t, dtype=np.float64), Tt[idx], frame="fixed")
            else:
                tau = np.zeros((len(idx), 3))                          # bugs: rotations only
        out[h] = (np.asarray(idx), np.asarray(R, dtype=np.float64), np.asarray(tau, dtype=np.float64) - np.mean(tau, 0))
    return out, None


# ------------------------------------------------------------------------------------------------------------------ export

def write_star(f, optics, rows, cols):
    L = ["# version 50001", "", optics.rstrip(), "", "data_particles", "", "loop_"] + [f"_{c} #{i + 1}" for i, c in enumerate(cols)]
    L += [" ".join(r) for r in rows]
    Path(f).write_text("\n".join(L) + "\n")


def export(out, sets, npass):
    prev = json.load(open(out / f"check{npass - 1}.json")) if npass > 1 else None
    man = json.load(open(out / "poses.json")) if (out / "poses.json").exists() else {}
    for u, s, c in units(sets):
        if prev is not None and u not in prev["redo"]:
            continue                                                  # registered well enough already
        optics, rows, px, N = read_particles_star(relion_work(s, c) / "particles.star")
        if SETS[s].get("px"):                                         # profile 'groel': the measured pixel size
            px = float(SETS[s]["px"])
            optics = set_optics_px(optics, px)
        d = out / u / f"stars{npass}"
        d.mkdir(parents=True, exist_ok=True)
        info = man.setdefault(u, dict(set=s, cluster=c, px=px, box=N, methods={}, steps={}))
        info.setdefault("passes", [])
        if npass not in info["passes"]:
            info["passes"].append(npass)
        split = {}
        for m in SETS[s]["methods"]:
            ph, Q = poses(s, c, m)
            if npass == 1:
                use = SETS[s].get("stored", True) and m in SCORE_RUNS.get(s, {})
                info["steps"][m] = stored_steps(s, m) if use else {"A": [], "B": []}
            steps = info["steps"][m] if npass == 1 else prev["cumulative"][u][m]
            for h, (idx, R, t) in ph.items():
                if not np.array_equal(split.setdefault(h, idx), idx):
                    raise UserError(f"{u} {m} {h}: a different particle split")
                for step in steps[h]:                                 # the cumulative moves, in order
                    R, t = compose(R, t, step["H"], step["s"])
                Rf = R if Q is None else np.einsum("nji,njk->nik", Q[idx], R)
                rel = to_relion(Rf, t, px)
                body = [(rows[int(i)][0], rows[int(i)][1], *(f"{x:.6f}" for x in r), "1") for i, r in zip(idx, rel)]
                write_star(d / f"{m}_{h}.star", optics, body, ["rlnImageName", "rlnCtfImage", "rlnAngleRot", "rlnAngleTilt",
                                                               "rlnAnglePsi", "rlnOriginXAngst", "rlnOriginYAngst",
                                                               "rlnOriginZAngst", "rlnOpticsGroup"])
                info["methods"].setdefault(m, {})[h] = dict(n=int(len(idx)), mean_shift_removed=True)
        print(f"[export] {u}: pass {npass}, {len(SETS[s]['methods'])} methods x 2 halves, px {px}, box {N}", flush=True)
    (out / "poses.json").write_text(json.dumps(man, indent=1))


# ------------------------------------------------------------------------------------------------------------------ remote

def ssh(cmd, timeout=120):
    if LOCAL:                                                         # this machine
        return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout)
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", HOST, cmd], capture_output=True, text=True,
                          timeout=timeout)


def scp(args, check=True):
    """scp [-q] [-r] src... dst with HOST:path on either side; with LOCAL a cp -r (HOST:path = path relative to the home
        folder)."""
    if not LOCAL:
        return subprocess.run(["scp"] + list(args), check=check)
    paths = [os.path.expanduser("~/" + a[len(HOST) + 1:]) if a.startswith(HOST + ":") else a for a in args if not a.startswith("-")]
    return subprocess.run(["cp", "-r"] + paths, check=check)


def remote(out, phase, start):
    """Write the phase's script into <out>/remote/, copy what the RELION machine lacks, optionally start it (setsid nohup).
    recon1 also runs, on TEST_UNITS, RELION's own half maps through relion_postprocess (a check of the postprocess step; RELION's
    own poses through our export, in stars1/relion_*, check the export); reconN (N >= 2) covers only the units that check(N -
    1) sent back; post makes
    the masks and runs relion_postprocess on each unit's last pass."""
    man = json.load(open(out / "poses.json"))
    rdir = f"{RROOT}/{out.name}"
    loc = out / "remote"
    loc.mkdir(exist_ok=True)
    npass = int(phase[5:]) if phase.startswith("recon") else None
    todo = [u for u, info in man.items() if npass is None or npass in info.get("passes", [])]
    if phase in ("postfix", "postfixR"):                              # the simulated units' corrected molecular mask only
        todo = list(json.load(open(out / "mask_fix.json")))
    jobs = []
    if npass == 1:
        for u in (x for x in TEST_UNITS if x in man):
            info = man[u]
            jobs.append(f"cd ~/{rdir}/{u} && mkdir -p pp_own && relion_mask_create --denovo --box_size {info['box']} --outer_radius "
                        f"{0.40 * info['box']:.2f} --width_soft_edge {0.08 * info['box']:.2f} --angpix {info['px']} --o own/sphere.mrc > own/mask.log 2>&1 "
                        f"&& relion_postprocess --i own/run_half1_class001_unfil.mrc --i2 own/run_half2_class001_unfil.mrc --mask own/sphere.mrc "
                        f"--force_mask --angpix {info['px']} --interpolate --o pp_own/postprocess > pp_own/log.txt 2>&1")
    for u in todo:
        info = man[u]
        s = info["set"]
        if npass is not None:
            for m in SETS[s]["methods"]:
                for h in "AB":
                    jobs.append(f"cd ~/{rdir}/{u} && nice -n 10 /usr/bin/time -v relion_reconstruct --i stars{npass}/{m}_{h}.star "
                                f"--o maps{npass}/{m}_{h}.mrc --3d_rot --ctf --angpix {info['px']} > logs{npass}/{m}_{h}.log 2>&1")
        elif phase == "postfix":
            ck = json.load(open(out / "mask_fix.json"))[u]
            last = ck["pass"]
            jobs.append(f"cd ~/{rdir}/{u} && mkdir -p pp masks_pp && relion_mask_create --i mask_input_fix.mrc --o masks_pp/molfix.mrc "
                        f"--lowpass {LOWPASS_A} --angpix {info['px']} --ini_threshold {ck['threshold']:.6g} --extend_inimask {EXTEND} "
                        f"--width_soft_edge {SOFT} --j 1 > logs_pp_maskfix.log 2>&1")
            for m in SETS[s]["methods"]:
                jobs.append(f"cd ~/{rdir}/{u} && while [ ! -s masks_pp/molfix.mrc ]; do sleep 5; done && sleep 5 && mkdir -p pp/{m}_molfix && nice -n 10 "
                            f"relion_postprocess --i maps{last}/{m}_A.mrc --i2 maps{last}/{m}_B.mrc --mask masks_pp/molfix.mrc --force_mask "
                            f"--angpix {info['px']} --interpolate --o pp/{m}_molfix/postprocess > pp/{m}_molfix/log.txt 2>&1")
        elif phase == "postfixR":                                     # the molfix mask (already there), randomisation from RAND_A
            ck = json.load(open(out / "mask_fix.json"))[u]
            last = ck["pass"]
            tag = f"molfixR{RAND_A:g}"
            for m in SETS[s]["methods"]:
                jobs.append(f"cd ~/{rdir}/{u} && test -s masks_pp/molfix.mrc && mkdir -p pp/{m}_{tag} && nice -n 10 "
                            f"relion_postprocess --i maps{last}/{m}_A.mrc --i2 maps{last}/{m}_B.mrc --mask masks_pp/molfix.mrc --force_mask "
                            f"--angpix {info['px']} --interpolate --randomize_at_A {RAND_A:g} --o pp/{m}_{tag}/postprocess > pp/{m}_{tag}/log.txt 2>&1")
        else:                                                         # post
            ck = json.load(open(out / "mask.json"))[u]
            last = ck["pass"]
            mks = SETS[s].get("masks", ("mol", "sphere"))
            mol = (f"relion_mask_create --i mask_input.mrc --o masks_pp/mol.mrc --lowpass {LOWPASS_A} --angpix {info['px']} "
                   f"--ini_threshold {ck['threshold']:.6g} --extend_inimask {EXTEND} --width_soft_edge {SOFT} --j 1 > logs_pp_mask.log 2>&1 && "
                   if "mol" in mks else "")
            jobs.append(f"cd ~/{rdir}/{u} && mkdir -p pp masks_pp && {mol}relion_mask_create --denovo --box_size {info['box']} "
                        f"--outer_radius {0.40 * info['box']:.2f} --width_soft_edge {0.08 * info['box']:.2f} --angpix {info['px']} "
                        f"--o masks_pp/sphere.mrc >> logs_pp_mask.log 2>&1")
            for m in SETS[s]["methods"]:
                for mk in mks:
                    jobs.append(f"cd ~/{rdir}/{u} && while [ ! -s masks_pp/sphere.mrc ]; do sleep 5; done && mkdir -p pp/{m}_{mk} && nice -n 10 "
                                f"relion_postprocess --i maps{last}/{m}_A.mrc --i2 maps{last}/{m}_B.mrc --mask masks_pp/{mk}.mrc --force_mask "
                                f"--angpix {info['px']} --interpolate --o pp/{m}_{mk}/postprocess > pp/{m}_{mk}/log.txt 2>&1")
    par = 8                                                           # at most 8 single-thread processes at once (of 48 cores)
    lines = ["#!/bin/bash", f"# sfsc-relion-score {phase} ({out.name}); written {time.strftime('%Y-%m-%d %H:%M')}; at most {par} at once, nice 10;",
             f"# watchdog: stop if MemAvailable < 80 GB. Starts when the 1-min load average is at most {CORE_LIMIT - par} (16 Nov; before: waited",
             f"# for the corrected-set RELION run), so that this script's {par} processes keep the machine within {CORE_LIMIT} busy cores.",
             f"source {ENV}", f"cd ~/{rdir}", f"while [ $(awk '{{print int($1 + 0.999)}}' /proc/loadavg) -gt {CORE_LIMIT - par} ]; do sleep 60; done",
             f"echo started $(date +%F_%T) > status_{phase}.txt", f"cat > jobs_{phase}.txt <<'EOF'"] + jobs + ["EOF",
             "( while sleep 20; do a=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo); "
             f"if [ \"$a\" -lt 80 ]; then echo \"$(date +%F_%T) MemAvailable $a GB < 80: stopped\" >> watchdog.txt; kill 0; fi; done ) &",
             "wd=$!",
             f"tr '\\n' '\\0' < jobs_{phase}.txt | xargs -0 -P {par} -I CMD bash -c CMD; rc=$?",
             "kill $wd 2>/dev/null",
             f"echo \"exit=$rc\" >> status_{phase}.txt; date +%F_%T >> status_{phase}.txt"]
    sh = loc / f"run_{phase}.sh"
    sh.write_text("\n".join(lines) + "\n")
    r = ssh(f"mkdir -p ~/{rdir}")
    if r.returncode != 0:
        raise CommandFailed(f"ssh mkdir ~/{rdir} failed: {r.stderr}")
    for u in todo:
        info = man[u]
        s, c = info["set"], info["cluster"]
        if npass is not None:
            ssh(f"mkdir -p ~/{rdir}/{u}/maps{npass} ~/{rdir}/{u}/logs{npass} ~/{rdir}/{u}/own")
            if npass == 1:
                if u in TEST_UNITS:                                   # RELION's own half maps and model (T2, T3)
                    run = relion_work(s, c) / "run"
                    scp(["-q", str(run / "run_half1_class001_unfil.mrc"), str(run / "run_half2_class001_unfil.mrc"),
                                    str(run / "run_model.star"), f"{HOST}:{rdir}/{u}/own/"], check=True)
                have = ssh(f"test -e ~/{rdir}/{u}/parts && echo yes").stdout.strip() == "yes"
                if not have:
                    if s in REMOTE_INPUTS and not LOCAL:            # locally the inputs are copied from relion_work
                        src = f"~/{RROOT}/{REMOTE_INPUTS[s]}"
                        r = ssh(f"cd ~/{rdir}/{u} && ln -s {src}/parts parts && (test -e {src}/masks && ln -s {src}/masks masks || true) "
                                f"&& (test -e {src}/wedge.mrc && ln -s {src}/wedge.mrc wedge.mrc || true)")
                        if r.returncode != 0:
                            raise CommandFailed(f"ssh: linking the inputs of {u} failed: {r.stderr}")
                    else:
                        w = relion_work(s, c)
                        items = [str(w / "parts")] + [str(w / x) for x in ("masks", "wedge.mrc") if (w / x).exists()]
                        scp(["-q", "-r"] + items + [f"{HOST}:{rdir}/{u}/"], check=True)
                        print(f"[remote] {u}: inputs copied", flush=True)
            scp(["-q", "-r", str(out / u / f"stars{npass}"), f"{HOST}:{rdir}/{u}/"], check=True)
        elif phase == "postfix":
            scp(["-q", str(out / u / "mask_input_fix.mrc"), f"{HOST}:{rdir}/{u}/"], check=True)
        elif (out / u / "mask_input.mrc").exists():
            scp(["-q", str(out / u / "mask_input.mrc"), f"{HOST}:{rdir}/{u}/"], check=True)
    scp(["-q", str(sh), f"{HOST}:{rdir}/"], check=True)
    print(f"[remote] {phase}: {len(jobs)} commands for {len(todo)} units -> {HOST}:~/{rdir}/run_{phase}.sh", flush=True)
    if start:
        # setsid -f forks and returns at once ("setsid nohup ... &" keeps the ssh session open until the timeout, though the
        # script runs); the check below reads the process list instead of trusting the ssh reply
        try:
            ssh(f"cd ~/{rdir} && setsid -f bash run_{phase}.sh > run_{phase}.out 2>&1 < /dev/null; echo started", timeout=60)
        except subprocess.TimeoutExpired:
            print("[remote] the start command did not return within 60 s; checking the process list", flush=True)
        time.sleep(5)
        r = ssh(f"ps -u $USER -o pid,etime,args | grep -v grep | grep 'bash run_{phase}.sh'")
        print(f"[remote] running: {r.stdout.strip() or 'NOT FOUND'}", flush=True)


def fetch(out, phase):
    rdir = f"{RROOT}/{out.name}"
    st = ssh(f"cat ~/{rdir}/status_{phase}.txt").stdout
    if "exit=" not in st:
        raise SystemExit(f"[fetch] {phase} not finished: {st.strip() or 'no status'}")
    man = json.load(open(out / "poses.json"))
    npass = int(phase[5:]) if phase.startswith("recon") else None
    fix = list(json.load(open(out / "mask_fix.json"))) if phase in ("postfix", "postfixR") else None
    for u, info in man.items():
        if fix is not None and u not in fix:
            continue
        if npass is not None:
            if npass not in info.get("passes", []):
                continue
            subs = [f"maps{npass}", f"logs{npass}"] + (["pp_own", "own"] if npass == 1 and u in TEST_UNITS else [])
        else:
            subs = ["pp", "masks_pp"]
        for sub in subs:
            if sub == "own" and not (u in TEST_UNITS):
                continue
            scp(["-q", "-r", f"{HOST}:{rdir}/{u}/{sub}", str(out / u)], check=True)
    scp(["-q", f"{HOST}:{rdir}/status_{phase}.txt", f"{HOST}:{rdir}/run_{phase}.out", str(out / "remote")], check=True)
    print(f"[fetch] {phase}: {st.strip()}", flush=True)


# ------------------------------------------------------------------------------------------------------------------- check

def read_map(f):
    import mrcfile
    with mrcfile.open(str(f), permissive=True) as m:
        return np.asarray(m.data, dtype=np.float64)


def k_of_pair(X, Y):
    """Shells to register on: up to where the pair's own FSC (soft sphere) first falls below 0.5, between 5 and K_REG. A fixed
        K of 20
    made the registrations of blurry start maps fit noise (B onto A 3.1 deg at corr 0.24)."""
    from sfsc_refine.fsc import halfmap as hs
    f = np.asarray(hs.fsc_curve(X, Y, hs.soft_sphere(X.shape[0]))[0])
    k = next((i for i in range(1, len(f)) if f[i] < 0.5), K_REG)
    return int(min(max(k - 1, 5), K_REG))


def method_moves(args):
    """One method's registrations on its unit's pass-N maps (a worker of `check`: one job per (unit, method), so the many
        methods of
    a profile such as 'iter' spread over the workers)."""
    out, u, info, npass, m, ref_pass, final = args
    from sfsc_refine.fsc import averages as rs
    from sfsc_refine.io import datasets as dataset_specs
    s, c = info["set"], info["cluster"]
    mp = out / u / f"maps{npass}"
    ident = dict(H=np.eye(3).tolist(), s=[0.0, 0.0, 0.0], corr=1.0, H_deg=0.0, K=0)
    A, B = to_odd(read_map(mp / f"{m}_A.mrc")), to_odd(read_map(mp / f"{m}_B.mrc"))
    kB = k_of_pair(A, B)
    regB = dict(rs.register(A, B, kB), K=kB)
    if final or (u == "ribosome_aligned" and m == "start") or not SETS[s].get("reg_ref", True):
        regR = ident                                                  # the last pass: only the FSC-relevant B onto A
    else:
        if SETS[s]["kind"] == "sim":
            ref = np.asarray(dataset_specs.truth_map(s, c), dtype=np.float64)
        else:
            rp = out / "ribosome_aligned" / f"maps{ref_pass}"
            ref = to_odd(read_map(rp / "start_A.mrc")) + to_odd(read_map(rp / "start_B.mrc"))
        full = A + rs.move(B, regB)
        kR = k_of_pair(ref, full)
        regR = dict(rs.register(ref, full, kR), K=kR)
    line = (f"[check {npass}] {u} {m}: B onto A {regB['H_deg']:.3f} deg, {np.linalg.norm(regB['s']):.3f} vox (K {kB}, corr {regB['corr']:.3f}); "
            f"onto reference {regR['H_deg']:.3f} deg, {np.linalg.norm(regR['s']):.3f} vox (K {regR['K']}, corr {regR['corr']:.3f})")
    return u, m, dict(B_onto_A=regB, onto_reference=regR), line


def check(out, npass):
    """Registrations on the pass-N RELION maps (units in parallel): B onto A, then the full map onto the unit's reference, each on
    the shells where the pair's own FSC is above 0.5 (k_of_pair). Pass MAX_PASS (2) is the last: its residual B onto A is only
    recorded, as the precision of the registration. Then the mask inputs (mask.json, <unit>/mask_input.mrc)."""
    from sfsc_refine.fsc import halfmap as hs
    from sfsc_refine.io import datasets as dataset_specs
    from sfsc_refine.fsc import volume as fm
    from sfsc_refine.relion import baseline as ral
    from concurrent.futures import ProcessPoolExecutor
    man = json.load(open(out / "poses.json"))
    prev = json.load(open(out / f"check{npass - 1}.json")) if npass > 1 else None
    final = npass >= MAX_PASS or "--final" in sys.argv
    rec = dict(npass=npass, final=final, moves={}, residual={}, redo=[],
               cumulative=json.loads(json.dumps(prev["cumulative"])) if prev else {},
               last_pass=dict(prev["last_pass"]) if prev else {})
    present = [u for u, info in man.items() if npass in info.get("passes", [])]
    ref_pass = npass if "ribosome_aligned" in present else rec["last_pass"].get("ribosome_aligned")
    def measured(s, m):              # profile 'iter': the last pass's residual (precision only) for the finals and starts alone
        return not (final and SETS[s].get("final_check_iters") is False and m.startswith(("relit", "e2it")))
    jobs = [(out, u, man[u], npass, m, ref_pass, final) for u in present for m in SETS[man[u]["set"]]["methods"]
            if measured(man[u]["set"], m)]
    workers = int(dict(a.lstrip("-").split("=", 1) for a in sys.argv[2:] if "=" in a).get("workers", "8"))
    per_unit = {u: {} for u in present}
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
        for u, m, mv, line in ex.map(method_moves, jobs):
            print(line, flush=True)
            per_unit[u][m] = mv
    results = []
    for u in present:
        moves = {m: per_unit[u][m] for m in SETS[man[u]["set"]]["methods"] if m in per_unit[u]}
        wd = max(float(mv["B_onto_A"]["H_deg"]) for mv in moves.values())
        wv = max(float(np.linalg.norm(mv["B_onto_A"]["s"])) for mv in moves.values())
        results.append((u, moves, wd, wv))
    for u, moves, wd, wv in results:
        info = man[u]
        rec["moves"][u] = moves
        rec["cumulative"].setdefault(u, {})
        for m, mv in moves.items():
            base = info["steps"][m] if npass == 1 else prev["cumulative"][u][m]
            stB = dict(H=mv["B_onto_A"]["H"], s=mv["B_onto_A"]["s"])
            stR = dict(H=mv["onto_reference"]["H"], s=mv["onto_reference"]["s"])
            rec["cumulative"][u][m] = {"A": base["A"] + [stR], "B": base["B"] + [stB, stR]}
        rec["residual"][u] = dict(deg=wd, vox=wv)
        rec["last_pass"][u] = npass
        if not final:
            rec["redo"].append(u)
        print(f"[check {npass}] {u}: largest B-onto-A residual {wd:.3f} deg, {wv:.3f} vox -> {'final' if final else 'pass %d' % (npass + 1)}", flush=True)
    (out / f"check{npass}.json").write_text(json.dumps(rec, indent=1))
    if rec["redo"]:
        print(f"[check {npass}] next: export --pass={npass + 1} (units {rec['redo']})", flush=True)
        return
    masks = {}
    for u, info in man.items():
        s, c = info["set"], info["cluster"]
        N, px, last = info["box"], info["px"], rec["last_pass"][u]
        if "mol" not in SETS[s].get("masks", ("mol", "sphere")):
            masks[u] = {"threshold": None, "source": "sphere mask only (profile)", "pass": last, "inside_fraction": None}
            print(f"[mask] {u}: sphere mask only", flush=True)
            continue
        if SETS[s]["kind"] == "sim":
            src = np.asarray(dataset_specs.truth_map(s, c), dtype=np.float64)[:N, :N, :N]
            note = "the protein's true map"
        else:
            mp = out / u / f"maps{last}"
            src = SIGN * np.mean([read_map(mp / f"{m}_A.mrc") + read_map(mp / f"{m}_B.mrc") for m in SETS[s]["methods"]], axis=0)
            note = f"the mean of all {len(SETS[s]['methods'])} methods' full maps (pass {last}), times {SIGN}"
        lp = fm.lowpass(to_odd(src), ((N + 1) * px) / LOWPASS_A, edge=2.0)[:N, :N, :N]   # shell index of 30 A in the (N+1) box
        sph = hs.soft_sphere(N + 1)[:N, :N, :N] > 0.5
        T = otsu(lp[sph])
        ral.APIX = px
        ral.write_vol(out / u / "mask_input.mrc", src)
        masks[u] = {"threshold": T, "source": note, "pass": last, "inside_fraction": float((lp[sph] > T).mean())}
        print(f"[mask] {u}: Otsu threshold {T:.4g} on the {LOWPASS_A:.0f} A low-pass ({note}); "
              f"{100 * masks[u]['inside_fraction']:.1f}% of the sphere above it", flush=True)
    (out / "mask.json").write_text(json.dumps(masks, indent=1))
    print("[check] every unit final; next: remote --phase=post", flush=True)


SIM_SIGN = -1.0      # the simulated true maps hold the protein negative (min -272 to -1959, max <= 0.27)


def maskfix(out, units):
    """The molecular mask of the simulated units again, with the protein made positive. The mask rule applied to the true map
        as it is
    inverts the mask because the simulated protein is negative (the Otsu threshold then keeps the background). Same rule otherwise
    (30 A low-pass, Otsu inside the soft sphere); written beside the old files: <unit>/mask_input_fix.mrc, mask_fix.json; the
    remote phase 'postfix' makes masks_pp/molfix.mrc and pp/<method>_molfix/."""
    from sfsc_refine.fsc import halfmap as hs
    from sfsc_refine.io import datasets as dataset_specs
    from sfsc_refine.fsc import volume as fm
    from sfsc_refine.relion import baseline as ral
    man = json.load(open(out / "poses.json"))
    rec = {}
    for u in units:
        info = man[u]
        s, c, N, px = info["set"], info["cluster"], info["box"], info["px"]
        if SETS[s]["kind"] != "sim":
            raise UserError(f"{u}: the comparison with the truth is for simulated sets only ({s} is not)")
        t = np.asarray(dataset_specs.truth_map(s, c), dtype=np.float64)[:N, :N, :N]
        if not (abs(t.min()) > 10 * abs(t.max())):
            raise UserError(f"{u}: the protein is not clearly negative ({t.min():.3g}, {t.max():.3g})")
        src = SIM_SIGN * t
        lp = fm.lowpass(to_odd(src), ((N + 1) * px) / LOWPASS_A, edge=2.0)[:N, :N, :N]
        sph = hs.soft_sphere(N + 1)[:N, :N, :N] > 0.5
        T = otsu(lp[sph])
        ral.APIX = px
        ral.write_vol(out / u / "mask_input_fix.mrc", src)
        rec[u] = {"threshold": T, "source": f"the protein's true map times {SIM_SIGN}", "pass": json.load(open(out / "mask.json"))[u]["pass"],
                  "inside_fraction": float((lp[sph] > T).mean())}
        print(f"[maskfix] {u}: Otsu threshold {T:.4g}; {100 * rec[u]['inside_fraction']:.1f}% of the sphere above it", flush=True)
    (out / "mask_fix.json").write_text(json.dumps(rec, indent=1))


# ------------------------------------------------------------------------------------------------------------------ reuse

REUSE_ALWAYS = ("relion",)                                            # scored again in every run: the check against the earlier run


def reuse_source(u, profile, arg, out):
    """The earlier run to reuse for unit u: the named run, or (auto) the newest run of this profile (summary file time) whose
    summary has the unit's 'relion' sphere FSC; None if there is none."""
    from sfsc_refine.utils import paths as runs
    if arg != "auto":
        d = run_dir(arg)
        return d if (d / "relion_score_summary.json").exists() else None
    best = None
    for d in runs.RESULTS_HOME.iterdir():                             # every run folder, any layout (runs.Home)
        f = d / "relion_score_summary.json"
        if naming.match_run(d.name)["label"] != "relion-score" or not f.exists():
            continue
        if d.resolve() == Path(out).resolve():
            continue
        pf = d / "profile.txt"
        if not pf.exists() or pf.read_text().strip() != profile:
            continue
        try:
            js = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if "sphere" not in js.get(u, {}).get("relion", {}):
            continue
        t = f.stat().st_mtime
        if best is None or t > best[0]:
            best = (t, d)
    return None if best is None else best[1]


def reuse_filter(out, profile, arg):
    """After the pass-1 export of every arm: drop the arms whose earlier score can be reused (see the module docstring)."""
    out = Path(out)
    man = json.loads((out / "poses.json").read_text())
    rec = {}
    for u, info in man.items():
        src = reuse_source(u, profile, arg, out)
        if "mol" in SETS[info["set"]].get("masks", ("mol", "sphere")):  # the molecular mask is made from all arms' maps: no reuse
            print(f"[reuse] {u}: profile uses the molecular mask (built from every arm's map); every arm scored", flush=True)
            src = None
        r = dict(earlier_run=None if src is None else src.name, reused={}, scored=[], changed=[])
        if src is not None:
            prev = json.loads((src / "relion_score_summary.json").read_text()).get(u, {})
            for m in list(info["methods"]):
                if m in REUSE_ALWAYS or "sphere" not in prev.get(m, {}):
                    continue
                first = prev[m]["sphere"].get("reused_from", src.name)    # the run that reconstructed it
                fd = run_dir(first) / u / "stars1"
                same = all((fd / f"{m}_{h}.star").exists() and
                           (fd / f"{m}_{h}.star").read_bytes() == (out / u / "stars1" / f"{m}_{h}.star").read_bytes() for h in "AB")
                if not same:
                    r["changed"].append(m)                                # the arm's poses differ from the scored ones: score again
                    continue
                r["reused"][m] = first
                del info["methods"][m]
                info["steps"].pop(m, None)
                for h in "AB":
                    (out / u / "stars1" / f"{m}_{h}.star").unlink()
        r["scored"] = sorted(info["methods"])
        rec[u] = r
        print(f"[reuse] {u}: from {r['earlier_run']}: {len(r['reused'])} arms reused, {len(r['scored'])} scored "
              f"({', '.join(r['scored'])})" + (f"; poses changed, scored again: {r['changed']}" if r["changed"] else ""), flush=True)
    (out / "poses.json").write_text(json.dumps(man, indent=1))
    (out / "reuse.json").write_text(json.dumps(dict(mode=arg, profile=profile, units=rec), indent=1))


# ------------------------------------------------------------------------------------------------------------------ report


from sfsc_refine.utils.cli import Options                       # noqa: E402

# every option main reads (tests/cpu/test_cli.py checks this); anything else stops the program
OPTIONS = Options(values=("resume", "scratch", "sets", "profile", "pass", "reuse", "phase", "units", "workers"),
                  flags=("final", "start"),
                  positional=1, prog="sfsc-relion-score")


@program
def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    OPTIONS.check()                           # stops on an unknown or malformed option
    args = dict(a.lstrip("-").split("=", 1) for a in sys.argv[2:] if "=" in a)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    from sfsc_refine.objective import shell_sfsc as oc
    from sfsc_refine.utils import provenance as provenance
    scratch = args.get("scratch")
    if "resume" in args:
        out = Path(args["resume"]) if os.path.isabs(args["resume"]) else (Path(scratch) / args["resume"] if scratch else run_dir(args["resume"]))
    else:
        provenance.require_clean_tree(scratch is not None)
        out, _ = oc.run_folder("relion-score", scratch=scratch)
        if scratch is None:
            oc.write_provenance(str(out), [config.package_file(__file__), "relion/baseline.py", "fsc/averages.py"],
                                dict(sets=args.get("sets"), host=HOST))
    out = Path(out)
    global SETS                                                       # the run's profile, kept in <run>/profile.txt
    pf = out / "profile.txt"
    profile = args.get("profile") or (pf.read_text().strip() if pf.exists() else "default")
    if pf.exists() and pf.read_text().strip() != profile:
        raise SystemExit(f"{out.name} was made with profile {pf.read_text().strip()}, not {profile}")
    pf.write_text(profile + "\n")
    if profile not in PROFILES:
        raise SystemExit(f"--profile={profile}: one of {sorted(PROFILES)} (the research project's other profiles are in its own "
                         "scoring script)")
    SETS = PROFILES[profile]()
    pj = out / "poses.json"
    if "resume" in args and pj.exists():              # a resumed run keeps the methods of its first export. The kms profile
        man_ = json.loads(pj.read_text())             # lists only the arms whose two halves exist, so an arm that finished mid-run
        for s_, cfg in SETS.items():                  # would enter pass 2 and stop it (KeyError)
            have = {m for inf in man_.values() if isinstance(inf, dict) and inf.get("set") == s_ for m in inf.get("methods", {})}
            if have:
                cfg["methods"] = tuple(m for m in cfg["methods"] if m in have)
    if cmd == "export":
        export(out, args.get("sets", ",".join(SETS)).split(","), int(args.get("pass", "1")))
        if int(args.get("pass", "1")) == 1 and args.get("reuse", "off") != "off":
            reuse_filter(out, profile, args["reuse"])
    elif cmd == "remote":
        remote(out, args["phase"], "--start" in sys.argv)
    elif cmd == "fetch":
        fetch(out, args["phase"])
    elif cmd == "check":
        check(out, int(args["pass"]))
    elif cmd == "maskfix":
        maskfix(out, args["units"].split(","))
    else:
        raise SystemExit(__doc__)
    print(f"output -> {out}", flush=True)


if __name__ == "__main__":
    main()
