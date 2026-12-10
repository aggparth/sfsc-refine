#!/usr/bin/env python3
"""The pre-aligned ribosome set with the contrast inversion of tomogram 2 undone.

Source: <data>/ribosome_aligned_bin2 (500 particles, 61^3, 5.24 A; start_R.npy, the shared wedge mask; see data_prep.ribosome).
Signs: ctf_check.json of a run folder (--signs), key "empirical_signs": per source tomogram, one sign per shell; only tomogram 2
is -1, in shells 13-17. Each particle's centred transform is multiplied by its tomogram's sign in the shell round(|xi|); the
factor depends on |xi| only, so the stored poses stay valid. The tomogram of each particle is found from the PyTom particle list
3-ParticleList.xml in the setting `ribosome_pytom_source`: with --labels=list (default) the particle number is its position
in the list; with --labels=scores it is its rank from 1 in the list ordered by scores.npy (same folder), descending (the file
numbering of the 1400-particle set).

  tomograms()        source tomogram of every list position
  apply_flip(F, numbers, signs)   the sign flip applied to a stack of volumes
  main()             writes the flipped set

    python -m sfsc_refine.data_prep.ribosome_flip --signs=<ctf-check run folder> [--src=ribosome_aligned_bin2]
                                                  [--dst=ribosome_aligned_bin2_flip2] [--labels=list|scores]
Output: <data>/<dst>/ particle_<n>.mrc, start_R.npy, manifest.json; and a record in a run folder ribosome-flip-prep.
(<data> is config.get("data").)
"""
import json
import os
import re
import shutil
import sys

import numpy as np

from sfsc_refine import config
from sfsc_refine.objective import shell_sfsc as oc
from sfsc_refine.data_prep import checks as rdc
from sfsc_refine.utils import paths as runs
from sfsc_refine.io.mrc import READ_mrc
from sfsc_refine.utils.errors import UserError, program

XML = os.path.join(config.get("ribosome_pytom_source"), "3-ParticleList.xml")
SCORES = os.path.join(config.get("ribosome_pytom_source"), "scores.npy")     # the ranking that numbers the 1400-particle set's files


def tomograms():
    """Source tomogram of every particle number (its position in the PyTom list)."""
    return [int(t) for t in re.findall(r'Origin="[^"]*tomogram_(\d+)_WBP', open(XML).read())]


def apply_flip(F, numbers, signs):
    """Each volume of F (n, D, D, D; D odd) times its tomogram's sign per shell round(|xi|) of the centred transform, as main()
    does for the DATA particles. signs: {tomogram: [sign per shell]}."""
    tomo = tomograms()
    D = F.shape[-1]
    g = np.arange(D) - D // 2
    sh = np.rint(np.sqrt(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2)).astype(int)
    ns = D // 2 + 1
    out = np.empty(F.shape, dtype=np.float64)
    for i, k in enumerate(numbers):
        s = np.asarray(signs[str(tomo[k])], dtype=np.float64)[np.minimum(sh, ns - 1)]
        out[i] = np.real(np.fft.ifftn(np.fft.ifftshift(np.fft.fftshift(np.fft.fftn(np.asarray(F[i], dtype=np.float64))) * s)))
    return out


def arg(name, default):
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return default


from sfsc_refine.utils.cli import Options                       # noqa: E402

# every option main reads (tests/cpu/test_cli.py checks this); anything else stops the program
OPTIONS = Options(values=("src", "dst", "labels", "signs"),
                  prog="sfsc-prep-ribosome-flip")


@program
def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    OPTIONS.check()                           # stops on an unknown or malformed option
    src = os.path.join(config.get("data"), arg("src", "ribosome_aligned_bin2"))
    dst = os.path.join(config.get("data"), arg("dst", "ribosome_aligned_bin2_flip2"))
    signs_run = arg("signs", None)
    if signs_run is None:
        raise SystemExit("--signs=RUN is needed: the run folder of the contrast-transfer-function check (ctf_check.json, "
                         "key empirical_signs)")
    if os.path.exists(dst):
        raise UserError(f"{dst} exists: not overwritten")
    out, _ = oc.run_folder("ribosome-flip-prep")
    signs = json.load(open(runs.RESULTS_HOME / signs_run / "ctf_check.json"))["empirical_signs"]
    man = json.load(open(os.path.join(src, "manifest.json")))
    tomo_all = [int(t) for t in re.findall(r'Origin="[^"]*tomogram_(\d+)_WBP', open(XML).read())]
    labels = arg("labels", "list")
    if labels not in ("list", "scores"):
        raise UserError(f"--labels={labels}: list or scores")
    if labels == "scores":                         # particle number = rank from 1 by SCORES, descending
        order = np.argsort(-np.load(SCORES), kind="stable")
        tomo_of = lambda k: tomo_all[int(order[int(k) - 1])]
    else:
        tomo_of = lambda k: tomo_all[k]
    D = int(man["D"])
    g = np.arange(D) - D // 2
    sh = np.rint(np.sqrt(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2)).astype(int)
    ns = D // 2 + 1
    os.makedirs(dst)
    flipped, per_tomo = 0, {}
    for k in man["particles"]:
        t = tomo_of(k)
        s = np.asarray(signs[str(t)], dtype=np.float64)[np.minimum(sh, ns - 1)]
        p = READ_mrc(os.path.join(src, f"particle_{k}.mrc")).astype(np.float64)
        q = np.real(np.fft.ifftn(np.fft.ifftshift(np.fft.fftshift(np.fft.fftn(p)) * s)))
        rdc.write_mrc(os.path.join(dst, f"particle_{k}.mrc"), q, man["apix"])
        per_tomo[t] = per_tomo.get(t, 0) + 1
        flipped += int((s < 0).any())
    shutil.copyfile(os.path.join(src, "start_R.npy"), os.path.join(dst, "start_R.npy"))
    new = dict(man, source=src, flip=dict(signs_run=signs_run, rule="empirical sign rule, docs/METHOD_CHANGES_MATHS.md M6", labels=labels,
                                          negative_shells={t: [i for i, x in enumerate(v) if x < 0] for t, v in signs.items()},
                                          particles_changed=flipped, per_tomogram=per_tomo))
    json.dump(new, open(os.path.join(dst, "manifest.json"), "w"), indent=1)
    rec = dict(src=src, dst=dst, n=len(man["particles"]), particles_changed=flipped, per_tomogram=per_tomo, signs=signs)
    oc.dump(out / "flip_prep.json", rec)
    print(f"{len(man['particles'])} particles written to {dst}; {flipped} changed (tomogram counts {per_tomo})")
    print("output ->", out)


if __name__ == "__main__":
    main()
