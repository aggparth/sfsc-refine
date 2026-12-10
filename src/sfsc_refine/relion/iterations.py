#!/usr/bin/env python3
"""Per-iteration poses of EMAN2 and RELION runs on the simulated five-protein sets, and the record of the chosen start iteration.

Used to start the optimiser from the poses of one iteration of an EMAN2 or RELION run (`pipelines.simulated`) and to score every
iteration (`relion.score`). Read-only on the runs; nothing here uses the true poses.

Per protein c and iteration k of the program's run, per half h (A = even, B = odd index within the protein):
  iterations  EMAN2: xf_kk.json, k = 1 .. the fewer iterations of the two halves; RELION: <relion_folder>/run/run_itkkk_data.star,
              k = 1 .. the last. RELION's final file (run_data.star) and EMAN2's iteration 0 are never candidates for a start.
  poses       EMAN2: R from `eman2.commands.poses_from` (the same as its final_R.npy at its last iteration); shifts tau =
              EMAN2's t with the axes reversed and the signs kept (permutation [2, 1, 0], signs +), the convention fixed in
              advance and independent of the true shifts. (Fitting the convention to the true shifts per half gave this one on
              all 10 halves of the cone10_loc10 set, within 0.06-0.15 voxel; on a set whose rotations are all near the
              identity the conventions tie.)
              RELION: `relion.baseline.ours_from_relion` at `relion.baseline.APIX` (4 A) applied to run_data.star
              (rlnRandomSubset 1 = half A, 2 = half B, asserted).

The start iteration is chosen by a separate run that scores every candidate iteration. For each iteration it builds the half
maps with `fsc.wedge_average.wedge_average` from the particles shifted by R (tau - mean tau), registers map B onto map A
rigidly and reads the FSC 0.143 crossing (interpolated shell; resolution = 364 / shell in A at the assumed
4 A per voxel). The rule: in the first resolution window (20-24 A, then 20-26 A) that has a candidate, take the iteration with the
finest 0.143 crossing among those where both halves' poses are within 20 deg median rotation distance of their own final poses
(common rotation removed) and whose FSC does not rise above 0.143 again after its first crossing; a tie goes to the earlier
iteration. If no iteration qualifies, each half uses its own first iteration within 20 deg. The run writes iter_fsc.json in a
run folder `Run_five-cluster-iter-fsc_<stamp>` with its checks (the pick at the final poses reproduces the final scoring's
FSC 0.143 crossing to 0.01 shell where the shift convention is the fixed one); `newest_choice` reads it back.
"""
import json
import os

import numpy as np

from sfsc_refine.fsc import wedge_average as fa                  # before any output redirection: it reconfigures stdout on import
from sfsc_refine import naming
from sfsc_refine.utils.errors import UserError


def eman2_poses(src, c, h, k, n):
    """(R, tau) of EMAN2's iteration k for one half of protein c in the run folder src (n particles in the half): R as
    `pipelines.simulated_eman2.run_eman2` saves it, tau = t with the axes reversed (the fixed convention; module docstring)."""
    from sfsc_refine.eman2 import commands as eb
    R, t = eb.poses_from(naming.find_arm(src, f"c{c}", h, "eman2") / f"xf_{k:02d}.json", n)
    return np.asarray(R, dtype=np.float64), np.asarray(t, dtype=np.float64)[:, ::-1].copy()


def relion_star(src, c, k):
    """RELION's data file of iteration k ('final': run_data.star) for protein c in the RELION run folder src."""
    rf = json.load(open(naming.find_arm(src, f"c{c}", "A", "relion") / "record.json"))["relion_folder"]
    return src / rf / "run" / ("run_data.star" if k == "final" else f"run_it{int(k):03d}_data.star")


def relion_poses(src, c, h, k, idx):
    """(R, tau) of RELION's iteration k ('final': run_data.star) for the particles idx (one half; rlnRandomSubset A 1, B 2),
        converted
    as `relion.baseline` converts run_data.star."""
    from sfsc_refine.relion import baseline as ral
    star = relion_star(src, c, k)
    opt = ral.read_star_block(star, "optics")
    px = float((opt[0] if isinstance(opt, list) else opt)["rlnImagePixelSize"])
    if not (abs(px - ral.APIX) < 1e-6):
        raise UserError(f"{star}: pixel size {px}, the import uses {ral.APIX}")
    got = {int(r["rlnImageName"].split("/p")[-1].split(".")[0]): r for r in ral.read_star_block(star, "particles")}
    R, T = [], []
    for i in idx:
        r = got[int(i)]
        if int(r["rlnRandomSubset"]) != {"A": 1, "B": 2}[h]:
            raise UserError(f"{star}: particle {i} rlnRandomSubset {r['rlnRandomSubset']} is not half {h}'s "
                            "(another half split)")
        Ri, ti = ral.ours_from_relion(*(float(r[x]) for x in ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi",
                                                             "rlnOriginXAngst", "rlnOriginYAngst", "rlnOriginZAngst")))
        R.append(Ri)
        T.append(ti)
    return np.array(R, dtype=np.float64), np.array(T, dtype=np.float64)


def relion_iterations(src, c):
    d = relion_star(src, c, 0).parent
    return sorted(int(p.name[6:9]) for p in d.glob("run_it???_data.star"))


def poses(program, src, c, h, k, idx):
    return eman2_poses(src, c, h, k, len(idx)) if program == "eman2" else relion_poses(src, c, h, k, idx)


def newest_choice(dataset, program, source, c):
    """(run name, its record for protein c): the newest five-cluster-iter-fsc run that chose for this set, program and source run,
    with all iterations scored and the protein's check passed (read by `pipelines.simulated`)."""
    from sfsc_refine.utils import paths as runs
    cand = []
    for p in runs.runs_labelled("five-cluster-iter-fsc"):
        f = p / "iter_fsc.json"
        if not f.exists():
            continue
        J = json.load(open(f))
        x = J.get("clusters", {}).get(f"c{c}")
        if (J.get("dataset") == dataset and J.get("program") == program and J.get("run") == source and J.get("all_iterations")
                and x is not None and x["check"].get("pass") is True):
            cand.append((os.path.getmtime(f), p.name, x))
    if not cand:
        raise UserError(f"no five-cluster-iter-fsc run has chosen a {program} start for {dataset} c{c} from {source} "
                        "with its check passed")
    _, rn, x = max(cand)
    return rn, x
