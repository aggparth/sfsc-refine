#!/usr/bin/env python3
"""Helpers for running the EMAN2 baseline: command wrapper, particle conversion and pose conversion.

EMAN2 is run from the environment whose bin folder is the setting `eman2_bin`, with LD_LIBRARY_PATH unset and that bin
folder first on PATH. The baseline is classical iterative refinement from identity: reference_0 is the plain average of the
particles at identity; each iteration runs e2spt_align.py (global rotation and translation search against the current
reference) and e2spt_average.py (the new reference). Two settings are used: `default` (EMAN2's defaults,
only --threads given) and `band` (--maxres = 91/K in Angstrom at pixel size 1, K the last shell where the half-map FSC at
identity is >= 0.143).

Box: EMAN2's 3D aligner needs an even box, so particles are clipped from 91^3 to 90^3 (the last plane on each axis; the
rotation centre stays at voxel 45 in both programs).

Pose convention: our pose R = P M^T P, with M the rotation of EMAN2's xform.align3d and P the axis reversal (EMAN2 indexes
x, y, z; our arrays are indexed z, y, x). This was checked on a noise-free map rotated by six known rotations (all matched
within 1.6 deg).

Contents:
  EMAN, P_REV  EMAN2 bin folder (setting `eman2_bin`), the axis-reversal matrix
  TO_HDF       EMAN2 script: converts a folder of p*.mrc particles to a 90^3 HDF stack and writes the average as ref_00.hdf
  READ_PARMS   EMAN2 script: converts an e2spt_align parameter file to JSON (rotation R, translation t, score per particle)
  eman(args, cwd, log)   runs EMAN2's python with args, appends the output to log, raises on a non-zero exit
  poses_from(xf_json, n) our-convention rotations (n, 3, 3) and translations (n, 3) from the JSON written by READ_PARMS

Was: s62_eman2_baseline.py.
"""
import json
import os
import subprocess

import numpy as np

from sfsc_refine import config
from sfsc_refine.fsc import wedge_average as fa                  # before the log tee: it reconfigures stdout on import

EMAN = config.get("eman2_bin")
P_REV = np.eye(3)[[2, 1, 0]]

TO_HDF = r'''
import sys, glob
from EMAN2 import *
d = sys.argv[1]; fs = sorted(glob.glob(d + "/p*.mrc")); avg = None
for i, f in enumerate(fs):
    e = EMData(f).get_clip(Region(0, 0, 0, 90, 90, 90)); e["apix_x"] = e["apix_y"] = e["apix_z"] = 1.0
    e.write_image(d + "/stack.hdf", i); avg = e.copy() if avg is None else avg + e
avg.mult(1.0 / len(fs)); avg.write_image(d + "/ref_00.hdf")
'''
READ_PARMS = r'''
import sys, json, numpy as np
from EMAN2jsondb import js_open_dict
js = js_open_dict(sys.argv[1]); out = {}
for k in js.keys():
    src, i = eval(k); M = np.array(js[k]["xform.align3d"].get_matrix()).reshape(3, 4)
    out[int(i)] = dict(R=M[:, :3].tolist(), t=M[:, 3].tolist(), score=float(js[k]["score"]))
json.dump(out, open(sys.argv[2], "w"))
'''


def eman(args, cwd, log):
    config.require("eman2_bin")
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    env["PATH"] = EMAN + os.pathsep + env.get("PATH", "")
    p = subprocess.run([os.path.join(EMAN, "python")] + args, cwd=cwd, env=env, capture_output=True, text=True)
    with open(log, "a") as f:
        f.write(f"$ {' '.join(args)}\n{p.stdout[-4000:]}\n{p.stderr[-4000:]}\nexit {p.returncode}\n")
    if p.returncode != 0:
        raise RuntimeError(f"EMAN2 failed: {' '.join(args[:2])} (see {log})")
    return p


def poses_from(xf_json, n):
    X = json.load(open(xf_json))
    M = np.array([X[str(i)]["R"] for i in range(n)])
    t = np.array([X[str(i)]["t"] for i in range(n)])
    return np.einsum("ij,nkj,lk->nil", P_REV, M, P_REV), t
