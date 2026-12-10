#!/usr/bin/env python3
"""EMAN2 and RELION baselines on the real data sets.

Each program gets the set's particles in the frame they are stored in, which is where pipelines.real_data starts, and starts from
the plain average of those particles (--start=FILE replaces it by a map in the particles' frame). The box size and voxel size of
the EMAN2 and RELION helper modules are module settings, set here for the set being run.
  frames    ribosome_unaligned (and the 1400-ribosome, apoferritin and EMPIAR-11843 sets): the DATA particles as stored (original
            orientations, one wedge); ribosome_aligned: the pre-aligned ribosomes binned as data_prep.ribosome bins them (Fourier
            crop 122 -> 61, z-scored), not turned back; groel_label0/1: the z-scored GroEL particles re-centred by the manifest's
            shift (data_prep.groel), not turned back. Both programs need an even box: the last plane on each axis is dropped
            (61 -> 60; GroEL 32 as is), so the centre index (D-1)/2 = 30 stays where the DATA particles have it; poses therefore
            carry over to the DATA particles.
  masks     EMAN2: none (its aligner rotate_translate_3d_tree and averager mean.tomo skip Fourier voxels near zero in each
            particle). RELION: one 3D CTF volume per particle (rlnCtfImage; Bharat et al. 2015): ribosome_unaligned the one
            wedge; ribosome_aligned each particle's stored mask (central 61^3, then 60^3); GroEL each corrected mask (66 deg
            wedge at the orientation Q_i of data_prep.groel)
  EMAN2     run_eman2: pipelines.simulated_eman2.run_eman2 (e2spt_align + e2spt_average per half), at most 20 iterations, stopped
            when the median pose change stays below 0.1 deg for 3 iterations in a row; its conversion is clipped to the set's box.
            Shifts: EMAN2's (x, y, z) translation read with the convention chosen on simulated data by the true shifts (axes
            reversed, signs +, as is); it is fixed here because real data have no true shifts
  eman2_rc  the same loop with the shift all particles share taken off each new reference (eman2_loop_recentred); output
            <set>/<half>/eman2_rc/. Without it the reference slid off-centre: on GroEL (32^3) it moved ~1.5x further each
            iteration until 97-100% of the particles were at the shift limit at iterations 10-11. A reference left empty by
            EMAN2's post-processing is rebuilt (REPOST, repost_guard)
  RELION    the settings of relion.baseline (relion_refine 5.0 3D auto-refine, RELION's defaults, one run for both halves as
            rlnRandomSubset 1 and 2), the set's voxel size, --particle_diameter 0.9 x box x voxel size (the full-weight diameter
            of the objective's sphere: ribosome 283 A, GroEL 173 A); --relion-set overrides listed flags. A converged run is
            never relaunched; RELION continues with its own --continue from the last complete iteration in relion_work/run
            (last_complete_iteration), and EMAN2 resumes after its last complete iteration. --import-from=DIR takes a converged
            run made on byte-identical inputs elsewhere (input_digest must be equal) instead of running RELION. The intermittent
            "zero non-zero weights" failure before iteration 1 completes is retried from a fresh start, at most --retries
            attempts in all (default 3); any other failure stops the job
  relion_local  RELION auto-refine with local searches from the stored poses and independent halves (run_relion_local), prepared
            here (--prepare-only: inputs, SHA256SUMS and command.txt) and run on the RELION machine; --imported-from=WHERE checks
            the returned run/ against SHA256SUMS and converts it with RELION's own pixel size
  output    <run>/<set>/<half>/<eman2|eman2_rc|relion|relion_local>/: final_R.npy and final_tau.npy relative to the set's DATA
            particles (for sets turned back by Q_i: R_i = Q_i R_frame,i and the same tau, so that the scoring builds the same
            map), final_R_rel_aligned.npy (R_frame: the pose relative to the stored frame), particle_index.npy, record.json

    python -m sfsc_refine.pipelines.real_baselines --resume=RUN --set=SET [--data=DIR] --method=eman2|eman2_rc|relion [--halves=A,B (EMAN2)]
                              [--threads=24] [--mpi=3] [--max-iter=N] [--sym=SYM (eman2_rc)] [--start=FILE]
                              [--import-from=DIR] [--retries=3] [--relion-set=sym:O,particle_diameter:180,...] [--gpu=0]
                              [--n=N --iter=N --scratch=DIR: smoke tests] [--allow-dirty]
    python -m sfsc_refine.pipelines.real_baselines --resume=RUN --set=groel_label<0|1> --method=relion_local
                              --prepare-only | --imported-from=WHERE [--relion-build=TEXT] [--mpi=3] [--threads=4]
Output: in the pipelines.real_data run folder RUN.
"""
import contextlib
import json
import os
import subprocess
import sys
import time

import numpy as np
from pathlib import Path

from sfsc_refine import config
from sfsc_refine.fsc import wedge_average as fa                  # before any output redirection: it reconfigures stdout on import
from sfsc_refine import naming
from sfsc_refine.utils.errors import UserError, program



def frame(name, data_root=None):
    """(particles in their stored frame at the even box, Q (identity for the unaligned set), RELION mask per particle or None,
    the one wedge, apix, manifest)."""
    from sfsc_refine.pipelines import real_data as ra
    from sfsc_refine.data_prep import checks as rdc
    from sfsc_refine.io import datasets as ds
    how = ds.REAL[name]["baseline_particles"]                    # io/datasets.json
    if how is None:
        raise SystemExit(f"{name}: the baselines have no reader for this set (io/datasets.json: baseline_particles null)")
    P, mask, Q, man = ra.load(name, data_root)
    apix = float(man["apix"])
    if how == "as stored":
        # (all in the tomogram's frame with one wedge, identity start; the *_flip2 sets have tomogram 2's inversion undone in
        # their DATA files by data_prep.ribosome_flip, so nothing is applied here)
        F = P
        masks = None
    elif how == "ribosome full size":                            # the aligned ribosomes, from the full-size files
        from sfsc_refine.data_prep import ribosome as rp
        F, masks = [], []
        for k in man["particles"]:
            F.append(rp.normalise(rp.fourier_crop(rdc.read_mrc(os.path.join(rdc.RIBO_P, f"particle_{k}.mrc")), 61)))
            M = rdc.read_mrc(os.path.join(rdc.RIBO_M, f"mask_{k}.mrc")) >= 0.5
            s = M.shape[0] // 2 - 30
            masks.append(M[s:s + 61, s:s + 61, s:s + 61])
        F, masks = np.stack(F), np.stack(masks)
        if ds.REAL[name].get("baseline_flip_signs"):   # tomogram 2's inversion undone: data_prep.ribosome_flip's sign rule (|xi| only)
            from sfsc_refine.data_prep import ribosome_flip as rfp
            from sfsc_refine.utils import paths as runs
            signs = json.load(open(runs.RESULTS_HOME / man["flip"]["signs_run"] / "ctf_check.json"))["empirical_signs"]
            F = rfp.apply_flip(F, man["particles"], signs)
    elif how == "groel source":
        from sfsc_refine.data_prep import groel_mask as gmf
        from sfsc_refine.data_prep import groel as gp
        cfg = json.load(open(os.path.join(gmf.G_DIR, "data_config.json")))
        byname = {gmf.rdc.num(os.path.basename(r["subtomogram"])): os.path.basename(r["subtomogram"]) for r in cfg}
        F = []
        for k in man["particles"]:
            v = rdc.read_mrc(os.path.join(gmf.G_DIR, "all_rotated_mrc", byname[k])).astype(np.float64)
            F.append(gp.shift((v - v.mean()) / v.std(), np.array(man["shift"])))
        F = np.stack(F)
        masks = np.stack([gp_wedge(Q[i], F.shape[-1], float(man["half_angle"])) for i in range(len(F))])
    D = F.shape[-1]
    N = D - (D % 2)
    cut = lambda v: v[..., :N, :N, :N]
    return cut(F).astype(np.float32), Q, None if masks is None else cut(masks).astype(np.float32), cut(mask).astype(np.float32), apix, man, N


def gp_wedge(Q, D, alpha):
    g = np.arange(D) - D // 2
    xi = np.stack(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).astype(float)
    q = Q @ xi
    w = (np.degrees(np.arctan2(np.abs(q[0]), np.abs(q[2]))) <= alpha) & (np.sqrt((xi ** 2).sum(0)) <= D / 2 - 1)
    return w.reshape((D,) * 3)


def save_half(hd, R_frame, tau, Q, idx, rec):
    hd.mkdir(parents=True, exist_ok=True)
    np.save(hd / "final_R_rel_aligned.npy", R_frame)
    np.save(hd / "final_R.npy", np.einsum("nij,njk->nik", Q[idx], R_frame))
    np.save(hd / "final_tau.npy", tau)
    np.save(hd / "particle_index.npy", idx)
    from sfsc_refine.objective import shell_sfsc as oc
    oc.dump(hd / "record.json", rec)


def run_eman2(name, out, halves, threads, iters, n_lim, data_root=None):
    from sfsc_refine.pipelines import simulated_eman2 as fca
    from sfsc_refine.eman2 import commands as eb
    F, Q, _, _, apix, man, N = frame(name, data_root)
    eb.TO_HDF = eb.TO_HDF.replace("Region(0, 0, 0, 90, 90, 90)", f"Region(0, 0, 0, {N}, {N}, {N})")
    assert f"{N}, {N}, {N}" in eb.TO_HDF
    for h, idx in fca.halves(len(F)).items():
        if h not in halves:
            continue
        sel = idx if n_lim is None else idx[:n_lim]
        hd = naming.arm_dir(out, name, h, "eman2")
        if (hd / "final_R.npy").exists():
            print(f"[{name}/{h}/eman2] done before; skipped", flush=True)
            continue
        naming.write_arm_config(hd, "sfsc-baselines-real", name, name, h, "eman2")   # what this arm is
        d = naming.arm_dir(out, name, h, "eman2_work")
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        print(f"[{name}/{h}/eman2] {len(sel)} particles, box {N}, start {time.strftime('%H:%M')}", flush=True)
        R, info = fca.run_eman2(F[sel], d, threads, iters, d / "eman2.log", settle=0.1, run=3)
        _, t = eb.poses_from(d / f"xf_{info['iterations']:02d}.json", len(sel))
        tau = np.asarray(t, dtype=np.float64)[:, ::-1]             # axes reversed, signs +, as is (module docstring)
        rec = dict(cluster=0, half=h, method="eman2", dataset=name, n=len(sel), particle_index_within_cluster=sel.tolist(),
                   ids=[man["particles"][i] for i in sel], wall_minutes=(time.time() - t0) / 60, shared_machine=True, box=N, apix=apix,
                   shift_convention="EMAN2 (x, y, z) -> array axes reversed, signs +, as is", work=str(d.relative_to(out)),
                   code="five_cluster_align.run_eman2 (e2spt_align + e2spt_average), real_baselines.py", **info)
        save_half(hd, R, tau, Q, sel, rec)
        print(f"[{name}/{h}/eman2] done in {rec['wall_minutes']:.1f} min: {info['iterations']} iterations, {info['stop_reason']}", flush=True)


RECENTRE = r'''
import sys
from EMAN2 import *
e = EMData(sys.argv[1]); dx, dy, dz = (float(v) for v in sys.argv[3:6])
e.process_inplace("xform", {"transform": Transform({"type": "eman", "tx": dx, "ty": dy, "tz": dz})})
e.write_image(sys.argv[2])
'''


# Script run under EMAN2's python by repost_guard: rebuilds a degenerate (empty or weak) reference. e2spt_average's
# post-processing Wiener-filters the even+odd average by the even/odd FSC; negative FSC values in low shells can leave an
# empty automask and a reference of ~0, after which every particle scores above the similarity threshold and nothing is
# averaged.
REPOST = r'''
# 17 Nov 2026 (apoferritin, --sym oct, half B, iteration 23): e2spt_average's post-processing Wiener-filters the even+odd average by
# the even/odd FSC (filter.wiener.byfsc, snrmult=2). With negative FSC values in low shells (unmasked FSC -0.39 at shell 2) the
# filtered map had no positive radial maximum, so its automask came out empty (max 8.7e-5), the masked FSC and the reference
# threed_23.hdf were ~0 (std 2e-8), every particle then scored above --simthr -0.1 at iteration 24, and e2spt_average averaged
# nothing (None). This script leaves EMAN2's output alone unless the reference is weak: std below WEAK = 0.3 of the raw
# even+odd average (17 Nov 15:55, after half A failed at iteration 16 with a weak, not empty, reference: over the 47 iterations
# of both halves the ratio was 0.52-0.73 or 0.00-0.12, nothing in between, and every weak one had a negative masked FSC in
# shells 1-6). Then it redoes e2spt_average's post-processing (the installed e2spt_average.py, lines 365-419, same processors and
# parameters) with the two FSC curves clipped at 0 before each Wiener filter, keeping EMAN2's files as *_degenerate.
import sys, os, shutil, subprocess
import numpy as np
from EMAN2 import EMData
WEAK = 0.3
def std_of(path):
    e = EMData(path)                  # kept alive: numpy() of a temporary EMData reads freed memory (gave inf and 3.9e8 in a test)
    return float(np.std(e.numpy().copy()))
d, it = sys.argv[1], int(sys.argv[2])
p = lambda s: os.path.join(d, s)
comb, ev, od = p("threed_%02d.hdf" % it), p("threed_%02d_even.hdf" % it), p("threed_%02d_odd.hdf" % it)
ave, avo = EMData(ev), EMData(od)
raw = ave + avo; raw.mult(0.5)
s_raw, s_ref = float(np.std(raw.numpy().copy())), std_of(comb)
if s_ref >= WEAK * s_raw:
    print("REPOST ok %d %.4g %.4g" % (it, s_ref, s_raw)); sys.exit(0)
for f in (comb, p("mask.hdf"), p("fsc_masked_%02d.txt" % it)):
    shutil.copyfile(f, f.replace(".hdf", "_degenerate.hdf").replace(".txt", "_degenerate.txt") if "mask.hdf" not in f
                    else p("mask_%02d_degenerate.hdf" % it))
def clipped(name):
    a = np.loadtxt(p(name)); a[:, 1] = np.clip(a[:, 1], 0, None)
    out = p(name.replace(".txt", "_clipped.txt")); np.savetxt(out, a, fmt="%.6f", delimiter="\t"); return out
vol = raw.copy()
vol.process_inplace("filter.wiener.byfsc", {"fscfile": clipped("fsc_unmasked_%02d.txt" % it), "snrmult": 2})
nx, apix = vol["nx"], vol["apix_x"]
md = vol.calc_radial_dist(nx // 2, 0, 1, 3)
rmax = int(nx / 2.2); vmax = max(md[:rmax]); act = False; mv = (0, 0)
for i in range(rmax):
    if md[i] > mv[0]: mv = md[i], i
    if not act and md[i] < 0.9 * vmax: continue
    act = True
    if md[i] < 0.2 * vmax:
        rmax = i; break
vmax = mv[0]
vol.process_inplace("mask.sharp", {"outer_radius": rmax})
mask = vol.process("mask.auto3d", {"threshold": vmax * .15, "radius": 0, "nshells": int(nx * 0.05 + 0.5 + 20 / apix), "nmaxseed": 24,
                                    "return_mask": 1})
mask.process_inplace("filter.lowpass.gauss", {"cutoff_freq": 1.0 / 40.0})
mask.write_compressed(p("mask.hdf"), 0, 8, erase=True)
ave.mult(mask); ave.write_compressed(p("tmp_even.hdf"), 0, 12, erase=True)
avo.mult(mask); avo.write_compressed(p("tmp_odd.hdf"), 0, 12, erase=True)
raw.mult(mask); raw.write_compressed(comb, 0, 12, erase=True)
e2 = os.path.join(os.path.dirname(sys.executable), "e2proc3d.py")
subprocess.run([sys.executable, e2, p("tmp_even.hdf"), p("fsc_masked_%02d.txt" % it), "--calcfsc=" + p("tmp_odd.hdf")], check=True)
subprocess.run([sys.executable, e2, comb, comb, "--process=filter.wiener.byfsc:fscfile=%s:snrmult=2" % clipped("fsc_masked_%02d.txt" % it)],
               check=True)
s_new = std_of(comb); mfrac = float((mask.numpy().copy() > 0.5).mean())
print("REPOST rebuilt %d %.4g %.4g mask>0.5 %.3f%s" % (it, s_new, s_raw, mfrac,
      "" if s_new >= WEAK * s_raw else " (still weak: kept, as EMAN2 would; iterations 1-2 are like this)"))
'''


def repost_guard(d, it, log):
    """Run REPOST on iteration it's EMAN2 output; True if the reference was empty or weak and has been rebuilt."""
    from sfsc_refine.eman2 import commands as eb
    (d / "repost.py").write_text(REPOST)
    p = eb.eman([str(d / "repost.py"), str(d), str(it)], d, log)
    return "REPOST rebuilt" in p.stdout


START_MAP = None    # --start=FILE: a map in the particles' frame that replaces the plain average as the first reference (EMAN2's
                    # ref_00.hdf, RELION's ref.mrc); None = the plain average
START_HDF = r'''
import sys
from EMAN2 import *
e = EMData(sys.argv[1]); e["apix_x"] = e["apix_y"] = e["apix_z"] = 1.0; e.write_image(sys.argv[2])
'''


def eman2_loop_recentred(Ph, d, threads, iters, log, settle, run, sym=None):
    """The loop of pipelines.simulated_eman2.run_eman2 (e2spt_align + e2spt_average, the same stop rule and resume) with one step
    added: after each average, the shift all particles share, m = mean of EMAN2's translations (x, y, z), is taken off the new
    reference, ref_it = threed_it moved by -m (EMAN2's xform processor, the transform e2spt_average applies to the particles), so
    the reference stays at the particles' mean position. Without it, on GroEL (32^3) the reference slid ~1.5x further each
    iteration until 97-100% of the particles were at the shift limit at iterations 10-11. The particles' shifts at the last
    iteration are relative to the re-centred reference; the scoring removes the mean shift anyway. sym: an EMAN2 point group
    imposed in e2spt_align / e2spt_average, or None."""
    from sfsc_refine.pipelines import simulated_eman2 as fca
    config.require("eman2_bin")
    from sfsc_refine.eman2 import commands as eb
    from sfsc_refine.eman2.settle import deviations
    from sfsc_refine.io.mrc import WRITE_mrc
    from sfsc_refine.objective import shell_sfsc as oc
    (d / "to_hdf.py").write_text(eb.TO_HDF)
    (d / "read_parms.py").write_text(eb.READ_PARMS)
    (d / "recentre.py").write_text(RECENTRE)
    if not (d / "ref_00.hdf").exists():
        for i, p in enumerate(Ph):
            WRITE_mrc(str(d / f"p{i:03d}.mrc"), np.asarray(p, dtype=np.float32))
        eb.eman([str(d / "to_hdf.py"), str(d)], d, log)
        if START_MAP is not None:                 # the given start map replaces the plain average
            from sfsc_refine.data_prep import checks as rdc
            N_ = Ph.shape[-1]
            WRITE_mrc(str(d / "start_map.mrc"), np.asarray(rdc.read_mrc(START_MAP), dtype=np.float32)[:N_, :N_, :N_])
            (d / "start_hdf.py").write_text(START_HDF)
            (d / "ref_00.hdf").unlink()
            eb.eman([str(d / "start_hdf.py"), str(d / "start_map.mrc"), str(d / "ref_00.hdf")], d, log)
            print(f"    EMAN2 start: {START_MAP} (not the plain average)", flush=True)
    for f in d.glob("p*.mrc"):
        f.unlink()
    th = str(min(int(threads), len(Ph)))
    traj, Rprev, stop = [], None, f"{iters} iterations"
    done = 0
    while all((d / f).exists() for f in (f"poses_{done + 1:02d}.npy", f"ref_{done + 1:02d}.hdf", f"traj_{done + 1:02d}.json")):
        done += 1
        traj.append(json.load(open(d / f"traj_{done:02d}.json")))
    if done:
        Rprev = R = np.load(d / f"poses_{done:02d}.npy")
        print(f"    EMAN2 (re-centred): resumed after iteration {done}", flush=True)
        if fca.settled(traj, settle, run):
            return R, dict(iterations=len(traj), threads=int(th), trajectory=traj, settle_deg=settle, settle_run=run, max_iterations=iters,
                           stop_reason=f"median pose change < {settle} deg in {run} iteration(s) in a row ({fca.last_changes(traj, run)})",
                           resumed_after=done, recentred=True)
        # a reference left empty by EMAN2's post-processing (see REPOST) is rebuilt before resuming; the shift taken off is the
        # one stored for that iteration
        if repost_guard(d, done, log):
            m0 = traj[-1]["mean_shift_xyz_vox"]
            (d / f"ref_{done:02d}.hdf").unlink()
            eb.eman([str(d / "recentre.py"), str(d / f"threed_{done:02d}.hdf"), str(d / f"ref_{done:02d}.hdf")] + [f"{-v:.6f}" for v in m0],
                    d, log)
            print(f"    EMAN2 (re-centred): iteration {done}'s reference was empty after EMAN2's post-processing; rebuilt with the "
                  f"FSC clipped at 0 (REPOST)", flush=True)
    for it in range(done + 1, iters + 1):
        symarg = [] if sym is None else ["--sym", sym]
        eb.eman([os.path.join(eb.EMAN, "e2spt_align.py"), str(d / "stack.hdf"), str(d / f"ref_{it - 1:02d}.hdf"), "--path", str(d),
                 "--iter", str(it), "--threads", th] + symarg, d, log)
        eb.eman([os.path.join(eb.EMAN, "e2spt_average.py"), "--path", str(d), "--iter", str(it), "--threads", th] + symarg, d, log)
        if repost_guard(d, it, log):
            print(f"    EMAN2 (re-centred) iteration {it}: the reference was empty after EMAN2's post-processing; rebuilt with the "
                  f"FSC clipped at 0 (REPOST)", flush=True)
        eb.eman([str(d / "read_parms.py"), str(d / f"particle_parms_{it:02d}.json"), str(d / f"xf_{it:02d}.json")], d, log)
        R, t = eb.poses_from(d / f"xf_{it:02d}.json", len(Ph))
        m = t.mean(0)
        if sym is not None:
            # with a cyclic symmetry imposed (e.g. c7; axis = EMAN2's z = array axis 0, the barrel axis) EMAN2 symmetrises about
            # the box's z axis, so only the shift along it is taken off the reference: taking the sideways mean off as well would
            # move the reference off the symmetry axis (the DATA particles sit 0.5 voxel from EMAN2's centre, 15.5 against 16).
            # A point group with axes in more than one direction (EMAN2's d, tet, oct, icos) fixes the centre in all three
            # directions (the box centre), so no shift is taken off the reference; only cN keeps the shift along z
            m = np.array([0.0, 0.0, m[2]]) if sym.lower().startswith("c") else np.zeros(3)
        if (d / f"ref_{it:02d}.hdf").exists():
            (d / f"ref_{it:02d}.hdf").unlink()
        eb.eman([str(d / "recentre.py"), str(d / f"threed_{it:02d}.hdf"), str(d / f"ref_{it:02d}.hdf")] + [f"{-v:.6f}" for v in m], d, log)
        np.save(d / f"poses_{it:02d}.npy", R)
        ch = float(np.median(deviations(Rprev, R))) if Rprev is not None else None
        traj.append(dict(iter=it, translation_median_vox=float(np.median(np.linalg.norm(t, axis=1))),
                         translation_max_vox=float(np.linalg.norm(t, axis=1).max()), median_change_deg=ch,
                         mean_shift_xyz_vox=[float(v) for v in m],
                         spread_about_mean_median_vox=float(np.median(np.linalg.norm(t - m, axis=1)))))
        oc.dump(d / f"traj_{it:02d}.json", traj[-1])        # written last: the iteration is complete
        print(f"    EMAN2 (re-centred) iteration {it}: mean shift ({m[0]:.2f}, {m[1]:.2f}, {m[2]:.2f}) vox taken off the reference; "
              f"spread about it {traj[-1]['spread_about_mean_median_vox']:.2f} vox"
              + (f"; median pose change {ch:.3f} deg" if ch is not None else ""), flush=True)
        Rprev = R
        if fca.settled(traj, settle, run):
            stop = f"median pose change < {settle} deg in {run} iterations in a row ({fca.last_changes(traj, run)})"
            break
    if settle is not None and stop.endswith("iterations"):
        stop = f"ceiling: {iters} iterations without settling (flagged)"
    return R, dict(iterations=len(traj), threads=int(th), trajectory=traj, settle_deg=settle, settle_run=run, max_iterations=iters,
                   stop_reason=stop, recentred=True)


def run_eman2_rc(name, out, halves, threads, iters, n_lim, sym=None, data_root=None):
    """As run_eman2, with the re-centred loop; output <set>/<half>/eman2_rc[_<sym>]/, work <set>/<half>/eman2_rc[_<sym>]_work/."""
    from sfsc_refine.pipelines import simulated_eman2 as fca
    from sfsc_refine.eman2 import commands as eb
    F, Q, _, _, apix, man, N = frame(name, data_root)
    eb.TO_HDF = eb.TO_HDF.replace("Region(0, 0, 0, 90, 90, 90)", f"Region(0, 0, 0, {N}, {N}, {N})")
    assert f"{N}, {N}, {N}" in eb.TO_HDF
    for h, idx in fca.halves(len(F)).items():
        if h not in halves:
            continue
        sel = idx if n_lim is None else idx[:n_lim]
        tag = "eman2_rc" + ("" if sym is None else f"_{sym}")
        hd = naming.arm_dir(out, name, h, tag)
        if (hd / "final_R.npy").exists():
            print(f"[{name}/{h}/{tag}] done before; skipped", flush=True)
            continue
        naming.write_arm_config(hd, "sfsc-baselines-real", name, name, h, tag)   # what this arm is
        d = naming.arm_dir(out, name, h, f"{tag}_work")
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        print(f"[{name}/{h}/{tag}] {len(sel)} particles, box {N}, symmetry {sym or 'none'}, start {time.strftime('%H:%M')}", flush=True)
        R, info = eman2_loop_recentred(F[sel], d, threads, iters, d / "eman2.log", settle=0.1, run=3, sym=sym)
        _, t = eb.poses_from(d / f"xf_{info['iterations']:02d}.json", len(sel))
        tau = np.asarray(t, dtype=np.float64)[:, ::-1]             # axes reversed, signs +, as is (module docstring)
        rec = dict(cluster=0, half=h, method=tag, symmetry=sym, start_map=START_MAP, dataset=name, n=len(sel), particle_index_within_cluster=sel.tolist(),
                   ids=[man["particles"][i] for i in sel], wall_minutes=(time.time() - t0) / 60, shared_machine=True, box=N, apix=apix,
                   shift_convention="EMAN2 (x, y, z) -> array axes reversed, signs +, as is", work=str(d.relative_to(out)),
                   code="real_baselines.eman2_loop_recentred (e2spt_align + e2spt_average, reference re-centred each iteration)", **info)
        save_half(hd, R, tau, Q, sel, rec)
        print(f"[{name}/{h}/{tag}] done in {rec['wall_minutes']:.1f} min: {info['iterations']} iterations, {info['stop_reason']}", flush=True)


def last_complete_iteration(run_dir):
    """The highest iteration N with run_itNNN_optimiser.star, _data.star, _sampling.star and both half models present and
    non-empty (an iteration stopped while writing is not used), or None."""
    import glob
    best = None
    for f in glob.glob(str(run_dir / "run_it*_optimiser.star")):
        n = int(os.path.basename(f)[6:9])
        need = [f"run_it{n:03d}_{s}" for s in ("optimiser.star", "data.star", "sampling.star", "half1_model.star", "half2_model.star")]
        if all((run_dir / x).exists() and (run_dir / x).stat().st_size > 0 for x in need):
            best = n if best is None else max(best, n)
    return best


def input_digest(d):
    """sha256 over the content of a RELION folder's inputs: for every parts/ and masks/ volume (sorted by name) and ref.mrc, the
    name, shape, voxel size and float32 data; particles.star as text. Not raw bytes: mrcfile stamps the creation time into the
    first header label (bytes 296-299 differ between identical volumes)."""
    import hashlib
    import mrcfile
    h = hashlib.sha256()
    vols = [f for sub in ("parts", "masks") for f in (sorted((d / sub).glob("*.mrc")) if (d / sub).exists() else [])] + [d / "ref.mrc"]
    for f in vols:
        with mrcfile.open(f, permissive=True) as m:
            # the path within the folder (parts/p000.mrc, masks/m000.mrc, ref.mrc), not f.parent.name/f.name: for ref.mrc the
            # latter is the folder's own name, so two folders with equal content would never match
            h.update(f"{f.relative_to(d).as_posix()} {m.data.shape} {float(m.voxel_size.x):.4f}".encode())
            h.update(np.ascontiguousarray(m.data, dtype=np.float32).tobytes())
    h.update((d / "particles.star").read_bytes())
    return h.hexdigest()


def relion_seed(run_dir):
    for f in [run_dir / "run_optimiser.star"] + sorted(run_dir.glob("run_it*_optimiser.star")):
        if f.exists():
            for line in open(f):
                if line.startswith("_rlnRandomSeed"):
                    return int(line.split()[1])
    return None


RETRY_TEXT = "zero non-zero weights were encountered"     # the intermittent failure at the start of iteration 1


def relion_overrides(spec):
    """--relion-set=sym:O,particle_diameter:180,healpix_order:3,offset_step:1 -> {"--sym": "O", ...}; each flag must be one of
    relion.baseline.DEFAULTS' flags and take a value."""
    from sfsc_refine.relion import baseline as ral
    if not spec:
        return {}
    out = {}
    for item in spec.split(","):
        k, v = item.split(":", 1)
        flag = "--" + k
        assert flag in ral.DEFAULTS and ral.DEFAULTS.index(flag) + 1 < len(ral.DEFAULTS) and not ral.DEFAULTS[ral.DEFAULTS.index(flag) + 1].startswith("--"), flag
        out[flag] = v
    return out


def run_relion(name, out, mpi, threads, n_lim, iters, gpu=None, import_from=None, retries=3, overrides=None, data_root=None,
               launch=None):
    from sfsc_refine.pipelines import simulated_eman2 as fca
    from sfsc_refine.relion import baseline as ral
    F, Q, masks, wedge, apix, man, N = frame(name, data_root)
    ral.N, ral.APIX = N, apix
    overrides = dict(overrides or {})
    dia = int(overrides.pop("--particle_diameter")) if "--particle_diameter" in overrides else round(0.9 * N * apix)
    settings = [x if ral.DEFAULTS[i - 1] != "--particle_diameter" else str(dia) for i, x in enumerate(ral.DEFAULTS)]
    settings = [overrides.get(settings[i - 1], x) if i > 0 else x for i, x in enumerate(settings)]
    H = fca.halves(len(F))
    if n_lim is not None:
        H = {h: v[:n_lim] for h, v in H.items()}
    if all((naming.arm_dir(out, name, h, "relion") / "final_R.npy").exists() for h in H):
        print(f"[{name}/relion] done before; skipped", flush=True)
        return
    for h in H:                                                 # what these arms are (both made by one RELION run)
        naming.write_arm_config(naming.arm_dir(out, name, h, "relion"), "sfsc-baselines-real", name, name, h, "relion")
    d = out / name / "relion_work"
    (d / "parts").mkdir(parents=True, exist_ok=True)
    (d / "masks").mkdir(exist_ok=True)
    t0 = time.time()
    ral.write_vol(d / "wedge.mrc", wedge)
    rows = []
    for h, sub in (("A", 1), ("B", 2)):
        for i in H[h]:
            f = d / "parts" / f"p{i:03d}.mrc"
            if not f.exists():
                ral.write_vol(f, F[i])
            if masks is None:
                m = "wedge.mrc"
            else:
                m = f"masks/m{i:03d}.mrc"
                if not (d / m).exists():
                    ral.write_vol(d / m, masks[i])
            rows.append((f"parts/p{i:03d}.mrc", m, sub, 1))
    ral.write_star(d / "particles.star", rows, ["rlnImageName", "rlnCtfImage", "rlnRandomSubset", "rlnOpticsGroup"])
    sel = np.concatenate([H["A"], H["B"]])
    if (d / "run" / "run_data.star").exists() and (d / "ref.mrc").exists():
        # a converged run is present (an import): its start map stays as it is, so that ref.mrc is not overwritten with the
        # plain average
        print(f"[{name}] a converged run is present: ref.mrc kept as it is", flush=True)
    elif START_MAP is None:
        ral.write_vol(d / "ref.mrc", F[sel].mean(0))
    else:                                         # the given start map
        from sfsc_refine.data_prep import checks as rdc
        ral.write_vol(d / "ref.mrc", np.asarray(rdc.read_mrc(START_MAP), dtype=np.float32)[:N, :N, :N])
        print(f"[{name}] RELION start: {START_MAP} (not the plain average)", flush=True)
    base = ["mpirun", "-n", str(mpi), "relion_refine_mpi"] if mpi > 1 else ["relion_refine"]
    (d / "run").mkdir(exist_ok=True)
    digest = input_digest(d)
    if import_from is not None:
        # import: a converged RELION run made on byte-identical copies of these inputs in another folder; refused unless the
        # input digests are equal
        src = Path(import_from)
        if input_digest(src) != digest:
            raise SystemExit(f"[{name}/relion] import refused: the inputs in {src} differ from {d} (sha256 of inputs)")
        if not (src / "run" / "run_data.star").exists():
            raise SystemExit(f"[{name}/relion] import refused: {src}/run has no run_data.star (not converged)")
        import shutil
        for f in sorted((src / "run").iterdir()):
            if f.is_file():
                shutil.copyfile(f, d / "run" / f.name)
        print(f"[{name}/relion] imported the converged run of {src} (inputs sha256 {digest[:16]} equal)", flush=True)
    attempts = 0
    p_returncode = 0
    if (d / "run" / "run_data.star").exists():
        print(f"[{name}/relion] a converged run is present in {d / 'run'}; not relaunched", flush=True)
    else:
        while True:
            attempts += 1
            last = last_complete_iteration(d / "run")
            if last is not None and last >= 1:      # not from iteration 0: RELION's --continue from run_it000 fails at start-up
                                                    # ("trying to read image with empty file name"); a fresh start costs only it000
                # RELION's own --continue from the last iteration whose files are all present; the refinement settings come from
                # that _optimiser.star, the computing options are given again as at the start
                cont = d / "run" / f"run_it{last:03d}_optimiser.star"
                compute = [x for i, x in enumerate(settings) if x in ("--dont_combine_weights_via_disc",) or
                           (i > 0 and settings[i - 1] == "--pool") or x == "--pool"]
                cmd = base + ["--continue", str(cont.relative_to(d)), "--o", "run/run", "--j", str(threads)] + compute + \
                      (["--iter", str(iters)] if iters else []) + (["--gpu", gpu] if gpu is not None else [])
                print(f"[{name}/relion] continuing after iteration {last} ({cont.name})", flush=True)
            else:
                cmd = base + ["--i", "particles.star", "--ref", "ref.mrc", "--o", "run/run", "--j", str(threads)] + settings + \
                      (["--iter", str(iters)] if iters else []) + (["--gpu", gpu] if gpu is not None else [])
            print(f"[{name}/relion] attempt {attempts}: {len(sel)} particles, box {N}, {apix} A, particle diameter {dia} A, "
                  f"{'one wedge' if masks is None else 'a mask per particle'}; {' '.join(cmd)}", flush=True)
            marker = f"===== real_baselines attempt {attempts} {time.strftime('%Y-%m-%d %H:%M:%S')} ====="
            with open(d / "relion.log", "a") as lg:
                lg.write("\n" + marker + "\n"); lg.flush()
                # launch: runs RELION (subprocess.run); relion.prepare passes its own, which writes command.txt instead
                p = (subprocess.run if launch is None else launch)(cmd, cwd=d, stdout=lg, stderr=subprocess.STDOUT)
            p_returncode = p.returncode
            if p.returncode == 0:
                break
            tail = open(d / "relion.log", errors="replace").read().split(marker)[-1]
            done_it = last_complete_iteration(d / "run")
            # retry only the intermittent zero-weights failure before iteration 1 completes (the same input, settings and seed
            # can fail once and pass twice); a fresh start each time
            if RETRY_TEXT in tail and (done_it is None or done_it == 0) and attempts < retries:
                print(f"[{name}/relion] attempt {attempts} failed with '{RETRY_TEXT}' before iteration 1 completed; starting again "
                      f"({attempts + 1} of at most {retries})", flush=True)
                continue
            break
    final = d / "run" / "run_data.star"
    if iters and not final.exists():
        its = sorted(d.glob("run/run_it*_data.star"))
        final = its[-1] if its else final
    if p_returncode or not final.exists():
        raise SystemExit(f"[{name}/relion] relion_refine failed (exit {p_returncode}, attempt {attempts}); see {d / 'relion.log'}")
    got = {int(r["rlnImageName"].split("/p")[-1].split(".")[0]): r for r in ral.read_star_block(final, "particles")}
    # RELION's origins are in A at the pixel size it ran with (its optics table), which may differ from the manifest's pixel size
    # (e.g. if the set was relabelled afterwards): convert with RELION's own pixel size
    opt = ral.read_star_block(final, "optics")
    px = float((opt[0] if isinstance(opt, list) else opt)["rlnImagePixelSize"])
    if abs(px - ral.APIX) > 1e-6:
        print(f"[{name}/relion] RELION ran at {px} A per pixel, the manifest now says {ral.APIX}: shifts converted at {px}", flush=True)
    ral.APIX = px
    model = ral.read_star_block(d / "run" / "run_model.star", "model_general") if (d / "run" / "run_model.star").exists() else []
    for h, sub in (("A", 1), ("B", 2)):
        R, T = [], []
        for i in H[h]:
            r = got[int(i)]
            if int(r["rlnRandomSubset"]) != sub:
                raise UserError(f"particle {i}: rlnRandomSubset {r['rlnRandomSubset']}, expected {sub}: "
                                "the RELION run used another half split")
            Ri, ti = ral.ours_from_relion(*(float(r[k]) for k in ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi",
                                                                 "rlnOriginXAngst", "rlnOriginYAngst", "rlnOriginZAngst")))
            R.append(Ri); T.append(ti)
        rec = dict(cluster=0, half=h, method="relion", start_map=START_MAP, dataset=name, n=len(H[h]), particle_index_within_cluster=H[h].tolist(),
                   ids=[man["particles"][i] for i in H[h]], wall_minutes=(time.time() - t0) / 60, wall_note="one RELION run for both halves",
                   shared_machine=True, box=N, apix=apix, relion_pixel_size_A=px, particle_diameter_A=dia, masks="one wedge" if masks is None else "one per particle",
                   relion_folder=str(d.relative_to(out)), settings=settings, gpu=gpu, relion_final_resolution_A=float(model[0]["rlnCurrentResolution"])
                   if model and "rlnCurrentResolution" in model[0] else None, code="relion_align.py functions (relion_refine 5.0), real_baselines.py",
                   inputs_sha256=digest, relion_random_seed=relion_seed(d / "run"), attempts=attempts,
                   imported_from=None if import_from is None else str(import_from))
        save_half(naming.arm_dir(out, name, h, "relion"), np.array(R), np.array(T), Q, H[h], rec)
    print(f"[{name}/relion] done in {(time.time() - t0) / 60:.1f} min", flush=True)


def sha256(f):
    import hashlib
    return hashlib.sha256(open(f, "rb").read()).hexdigest()


# run_relion_local: the settings that differ from run_relion's. Local searches from iteration 1: a starting healpix order at or
# above the local-search order switches RELION 5 auto-refine to local searches at iteration 0 (ml_optimiser.cpp), centred on the
# input angles, within about +-3 sigma_ang.
LOCAL = {"--healpix_order": "3", "--auto_local_healpix_order": "3"}
LOCAL_EXTRA = ["--sigma_ang", "5"]
G_ANGLES = (0.0, 90.0, 0.0)  # RELION (rot, tilt, psi) every particle starts at. At tilt 0 the local search is degenerate (rot and psi turn
                             # about the same axis; a smoke run moved particles a median 25 deg, up to 169, in iteration 1), so
                             # the start reference is turned by G (ours_from_relion(G_ANGLES)) and every particle starts at G_ANGLES,
                             # which is the stored pose; the final poses are turned back: R = R_relion G^T, tau = G tau_relion
BASE_APIX = 6.0          # the voxel size the GroEL baseline runs were made at: --ini_high and --low_resol_join_halves (A) scale with
                         # apix / BASE_APIX so that they keep the baseline's shells (3.2 and 4.8 at box 32)


def run_relion_local(name, out, mpi, threads, n_lim, iters, prepare=False, imported=None, build=None, data_root=None):
    """RELION auto-refine with local searches from the stored poses and independent halves (a start score for the stored
    alignment). Particles, per-particle masks, the halves (rlnRandomSubset) and the start reference (the plain average of all
    particles at the stored poses) are those of run_relion: the particles are in the stored frame, where every stored pose is the
    identity, so every particle starts at angles 0 and origins 0. Settings: relion.baseline.DEFAULTS with LOCAL and LOCAL_EXTRA,
    every particle starting at G_ANGLES against the start map turned by G (the same as the stored pose, without the degenerate
    tilt 0), the particle diameter 0.9 x box x apix, and --ini_high / --low_resol_join_halves scaled by apix / BASE_APIX.
    --prepare-only: the inputs, SHA256SUMS and command.txt, nothing run (the run is made on the RELION machine).
    --imported-from=WHERE: the returned run/ checked against SHA256SUMS (inputs not rewritten) and converted with RELION's own
    pixel size. Output <set>/<half>/relion_local/, work <set>/relion_local_work/."""
    from sfsc_refine.pipelines import simulated_eman2 as fca
    from sfsc_refine.relion import baseline as ral
    F, Q, masks, wedge, apix, man, N = frame(name, data_root)
    ral.N, ral.APIX = N, apix
    dia = round(0.9 * N * apix)
    settings = list(ral.DEFAULTS)
    for i, x in enumerate(settings[:-1]):
        if x == "--particle_diameter":
            settings[i + 1] = str(dia)
        elif x in ("--ini_high", "--low_resol_join_halves"):
            settings[i + 1] = f"{float(settings[i + 1]) * apix / BASE_APIX:g}"
        elif x in LOCAL:
            settings[i + 1] = LOCAL[x]
    settings += LOCAL_EXTRA
    H = fca.halves(len(F))
    if n_lim is not None:
        H = {h: v[:n_lim] for h, v in H.items()}
    if all((naming.arm_dir(out, name, h, "relion_local") / "final_R.npy").exists() for h in H):
        print(f"[{name}/relion_local] done before; skipped", flush=True)
        return
    for h in H:                                                 # what these arms are (both made by one RELION run)
        naming.write_arm_config(naming.arm_dir(out, name, h, "relion_local"), "sfsc-baselines-real", name, name, h,
                                "relion_local")
    d = out / name / "relion_local_work"
    sel = np.concatenate([H["A"], H["B"]])
    cmd = (["mpirun", "-n", str(mpi), "relion_refine_mpi"] if mpi > 1 else ["relion_refine"]) + \
          ["--i", "particles.star", "--ref", "ref.mrc", "--o", "run/run", "--j", str(threads)] + settings + (["--iter", str(iters)] if iters else [])
    t0 = time.time()
    if imported is None:
        (d / "parts").mkdir(parents=True, exist_ok=True)
        (d / "masks").mkdir(exist_ok=True)
        rows = []
        for h, sub in (("A", 1), ("B", 2)):
            for i in H[h]:
                f, m = f"parts/p{i:03d}.mrc", f"masks/m{i:03d}.mrc"
                if not (d / f).exists():
                    ral.write_vol(d / f, F[i])
                if not (d / m).exists():
                    ral.write_vol(d / m, masks[i])
                rows.append((f, m, sub, 1, *G_ANGLES, 0, 0, 0))
        ral.write_star(d / "particles.star", rows, ["rlnImageName", "rlnCtfImage", "rlnRandomSubset", "rlnOpticsGroup", "rlnAngleRot",
                                                    "rlnAngleTilt", "rlnAnglePsi", "rlnOriginXAngst", "rlnOriginYAngst", "rlnOriginZAngst"])
        from sfsc_refine.fsc import volume as fm
        G = ral.ours_from_relion(*G_ANGLES, 0.0, 0.0, 0.0)[0]
        ral.write_vol(d / "ref.mrc", fm.rotate_volume(F[sel].mean(0), G))      # the start map turned by G (rotate(v, A) then B = AB)
        if prepare:
            names = ["particles.star", "ref.mrc"] + [x for r in rows for x in r[:2]]
            (d / "SHA256SUMS").write_text("".join(f"{sha256(d / f)}  {f}\n" for f in names))
            (d / "command.txt").write_text(" ".join(cmd) + "\n")
            print(f"[{name}/relion_local] {len(sel)} particles, box {N}, {apix} A; inputs prepared ({len(names)} files in SHA256SUMS), "
                  f"not run; {' '.join(cmd)}", flush=True)
            return
        raise SystemExit("relion_local runs only on the new machine: use --prepare-only here and --imported-from after the run")
    bad = [f for s, f in (l.split("  ", 1) for l in (d / "SHA256SUMS").read_text().splitlines()) if sha256(d / f) != s]
    if bad:
        raise SystemExit(f"[{name}/relion_local] import refused: {len(bad)} inputs differ from SHA256SUMS (first {bad[0]})")
    final = d / "run" / "run_data.star"
    if iters and not final.exists():
        its = sorted(d.glob("run/run_it*_data.star"))
        final = its[-1] if its else final
    if not final.exists():
        raise SystemExit(f"[{name}/relion_local] no {final}: the run has not come back or did not finish")
    print(f"[{name}/relion_local] imported from {imported} (inputs match SHA256SUMS); converting {final.name}", flush=True)
    got = {int(r["rlnImageName"].split("/p")[-1].split(".")[0]): r for r in ral.read_star_block(final, "particles")}
    opt = ral.read_star_block(final, "optics")
    px = float((opt[0] if isinstance(opt, list) else opt)["rlnImagePixelSize"])
    ral.APIX = px                                # RELION's origins (A) at the pixel size it ran with
    model = ral.read_star_block(d / "run" / "run_model.star", "model_general") if (d / "run" / "run_model.star").exists() else []
    its = sorted(d.glob("run/run_it*_data.star"))
    G = ral.ours_from_relion(*G_ANGLES, 0.0, 0.0, 0.0)[0]
    for h, sub in (("A", 1), ("B", 2)):
        R, T = [], []
        for i in H[h]:
            r = got[int(i)]
            if int(r["rlnRandomSubset"]) != sub:
                raise UserError(f"particle {i}: rlnRandomSubset {r['rlnRandomSubset']}, expected {sub}: "
                                "the RELION run used another half split")
            Ri, ti = ral.ours_from_relion(*(float(r[k]) for k in ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi",
                                                                 "rlnOriginXAngst", "rlnOriginYAngst", "rlnOriginZAngst")))
            R.append(Ri @ G.T); T.append(G @ ti)      # against the unturned start map (G_ANGLES)
        rec = dict(cluster=0, half=h, method="relion_local", dataset=name, n=len(H[h]), particle_index_within_cluster=H[h].tolist(),
                   ids=[man["particles"][i] for i in H[h]], wall_note="one RELION run for both halves, made on the new machine",
                   box=N, apix=apix, relion_pixel_size_A=px, particle_diameter_A=dia, masks="one per particle", settings=settings,
                   command=" ".join(cmd), relion_folder=str(d.relative_to(out)), iterations=len(its) - 1 if its else None,
                   relion_final_resolution_A=float(model[0]["rlnCurrentResolution"]) if model and "rlnCurrentResolution" in model[0] else None,
                   code="real_baselines.run_relion_local (relion_refine 5.0.1, local searches from the stored poses)",
                   relion_build=build, imported_from=str(imported), inputs_sha256=sha256(d / "SHA256SUMS"),
                   relion_random_seed=relion_seed(d / "run"))
        save_half(naming.arm_dir(out, name, h, "relion_local"), np.array(R), np.array(T), Q, H[h], rec)
    print(f"[{name}/relion_local] converted ({(time.time() - t0) / 60:.1f} min; RELION's final resolution "
          f"{model[0].get('rlnCurrentResolution') if model else '?'} A at {px} A per pixel)", flush=True)


from sfsc_refine.utils.cli import Options                       # noqa: E402

# every option main reads (tests/cpu/test_cli.py checks this); anything else stops the program
OPTIONS = Options(values=("scratch", "resume", "set", "method", "start", "data", "n", "max-iter", "iter", "halves", "threads",
                          "sym", "mpi", "imported-from", "relion-build", "gpu", "import-from", "retries", "relion-set"),
                  flags=("allow-dirty", "prepare-only"),
                  prog="sfsc-baselines-real")


@program
def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    OPTIONS.check()                           # stops on an unknown or malformed option
    from sfsc_refine.utils import run_folder as B
    from sfsc_refine.utils import provenance as provenance
    from sfsc_refine.utils import paths as runs
    from pathlib import Path
    args = dict(a.lstrip("-").split("=", 1) for a in sys.argv[1:] if "=" in a)
    scratch = args.get("scratch")
    provenance.require_clean_tree("--allow-dirty" in sys.argv or scratch is not None)
    out = Path(args["resume"]) if os.path.isabs(args["resume"]) else runs.RESULTS_HOME / args["resume"]
    logs = out if os.path.isabs(args["resume"]) else runs.LOGS_HOME / args["resume"]
    logs.mkdir(parents=True, exist_ok=True)
    name, method = args["set"], args["method"]
    global START_MAP
    if "start" in args:                                         # --start=FILE (relative to the set folder or absolute)
        from sfsc_refine.pipelines import real_data as ra
        START_MAP = args["start"] if os.path.isabs(args["start"]) else os.path.join(ra.set_dir(name, args.get("data")), args["start"])
        if not os.path.exists(START_MAP):
            raise UserError(f"start map missing: {START_MAP} (--start)")
    n_lim = int(args["n"]) if "n" in args else None
    if not ((n_lim is None and "iter" not in args) or scratch is not None):
        raise UserError("--n and --iter are for smoke tests only")
    with open(logs / f"real-baselines_{method}_{name}.log", "a", encoding="utf-8") as lf:
        tee = B._Tee(lf, sys.__stdout__)
        with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
            if method in ("eman2", "eman2_rc"):
                # --max-iter=N: the iteration ceiling of a real run; --iter stays a smoke-test flag
                if "max-iter" in args and "iter" in args:
                    raise UserError("give --iter (smoke tests) or --max-iter, not both")
                if "max-iter" in args:
                    args["iter"] = args["max-iter"]
                if method == "eman2":
                    run_eman2(name, out, args.get("halves", "A,B").split(","), int(args.get("threads", 24)), int(args.get("iter", 20)), n_lim,
                              data_root=args.get("data"))
                else:
                    run_eman2_rc(name, out, args.get("halves", "A,B").split(","), int(args.get("threads", 24)), int(args.get("iter", 20)), n_lim,
                                 sym=args.get("sym"), data_root=args.get("data"))
            elif method == "relion_local":
                run_relion_local(name, out, int(args.get("mpi", 3)), int(args.get("threads", 4)), n_lim,
                                 int(args["iter"]) if "iter" in args else None, prepare="--prepare-only" in sys.argv,
                                 imported=args.get("imported-from"), build=args.get("relion-build"), data_root=args.get("data"))
            else:
                run_relion(name, out, int(args.get("mpi", 3)), int(args.get("threads", 8)), n_lim, int(args["iter"]) if "iter" in args else None,
                           args.get("gpu"), import_from=args.get("import-from"), retries=int(args.get("retries", 3)),
                           overrides=relion_overrides(args.get("relion-set")), data_root=args.get("data"))
    print(f"output -> {out}")


if __name__ == "__main__":
    main()
