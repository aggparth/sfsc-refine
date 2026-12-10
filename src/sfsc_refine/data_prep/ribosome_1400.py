#!/usr/bin/env python3
"""Prepares the 1400 ribosome particles the way the unaligned 500 are prepared (data_prep.ribosome).

Input: the setting `ribosome_1400_source` (top_1400_particles_mrc/ and wedge_mask.mrc). The particles are in their original
orientations (2.62 A per voxel), with the same missing wedge as original_500.

  particles  top_1400_particles_mrc/particle_<rank>.mrc (192^3) binned exactly as data_prep.ribosome bins original_500: Fourier
             crop 192 -> 96 (5.24 A), the central 61^3, z-scored; start pose: identity
  wedge      the one wedge of the unaligned set (<data>/ribosome_bin2_wedge_mask_61.mrc, the analytic +-60 deg wedge about array
             axis 1), used only if the set's own wedge_mask.mrc agrees with that analytic wedge at 192^3 (intersection over
             union >= 0.95 inside the sphere); the run stops otherwise
  subsets    random, nested, so that the number of particles is not mixed with particle quality (the files are ranked): one
             permutation of the 1400 (numpy default_rng(SEED)); N = 500, 1000, 1400 are its first N; halves A = even position, B =
             odd position in that order (as for every set, see pipelines.simulated_eman2.halves), so the halves are nested too
             (250, 500, 700 each)
Output: <data>/ribosome_1400_bin2/ (all 1400 binned, manifest with the permutation), <data>/ribosome_1400_n500, _n1000, _n1400
(each a set for pipelines.real_data / real_baselines / fsc.averages: particle_<rank>.mrc in subset order, start_R.npy identity,
manifest.json); a run folder ribosome-1400-prep with prep.json. <data> is config.get("data").

    python -m sfsc_refine.data_prep.ribosome_1400 [--n=N --scratch=DIR]
"""
import json
import os
import shutil
import sys
import time

import numpy as np
from sfsc_refine import config
from sfsc_refine.utils.errors import UserError, program

SOURCE_1400 = config.get("ribosome_1400_source")
SEED = 20261108
SIZES = (500, 1000, 1400)


from sfsc_refine.utils.cli import Options                       # noqa: E402

# every option main reads (tests/cpu/test_cli.py checks this); anything else stops the program
OPTIONS = Options(values=("scratch", "n"),
                  prog="sfsc-prep-ribosome-1400")


@program
def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    OPTIONS.check()                           # stops on an unknown or malformed option
    from sfsc_refine.objective import shell_sfsc as oc
    from sfsc_refine.utils import provenance as provenance
    from sfsc_refine.data_prep import checks as rdc
    from sfsc_refine.data_prep import ribosome as rp
    args = dict(a.lstrip("-").split("=", 1) for a in sys.argv[1:] if "=" in a)
    scratch = args.get("scratch")
    n_lim = int(args["n"]) if "n" in args else None
    provenance.require_clean_tree(scratch is not None)
    out, _ = oc.run_folder("ribosome-1400-prep", scratch=scratch)
    if not scratch:
        oc.write_provenance(str(out), [config.package_file(__file__), "data_prep/ribosome.py"], dict(seed=SEED, sizes=SIZES))
    data_root = config.get("data") if not scratch else str(out)
    t0 = time.time()
    # the wedge: the set's own file against the analytic wedge of the unaligned set, at 192^3
    Wf = rdc.read_mrc(f"{SOURCE_1400}/wedge_mask.mrc") >= 0.5
    g = rp.grid(192)
    rad = np.sqrt((g ** 2).sum(0))
    inside = rad <= 192 / 2 - 2
    Wa = rp.wedge(np.eye(3), g)
    wf = Wf.reshape(-1)
    iou = float((Wa & wf)[inside].sum() / (Wa | wf)[inside].sum())
    res = dict(wedge_iou_file_vs_analytic_192=round(iou, 4))
    print(f"wedge_mask.mrc against the analytic +-60 deg wedge about axis 1 (192^3, inside the sphere): IoU {iou:.4f}", flush=True)
    if not (iou >= 0.95):
        raise UserError("the 1400 set's wedge differs from ribosome_unaligned's; not prepared")
    files = sorted(os.listdir(f"{SOURCE_1400}/top_1400_particles_mrc"))[:n_lim]
    ranks = [int(rdc.num(f)) for f in files]
    allg = os.path.join(data_root, "ribosome_1400_bin2")
    os.makedirs(allg, exist_ok=True)
    for f, k in zip(files, ranks):
        v = rp.fourier_crop(rdc.read_mrc(f"{SOURCE_1400}/top_1400_particles_mrc/{f}"), 96)
        v = v[48 - 30:48 + 31, 48 - 30:48 + 31, 48 - 30:48 + 31]
        rdc.write_mrc(os.path.join(allg, f"particle_{k}.mrc"), rp.normalise(v), rp.APIX)
    perm = np.random.default_rng(SEED).permutation(len(ranks))
    order = [ranks[i] for i in perm]
    json.dump(dict(source=f"{SOURCE_1400}/top_1400_particles_mrc", particles=ranks, D=rp.D, apix=rp.APIX, binning="Fourier crop 192 -> 96, central 61^3",
                   permutation_seed=SEED, permutation=order), open(os.path.join(allg, "manifest.json"), "w"), indent=1)
    sizes = [n for n in SIZES if n <= len(ranks)] or [len(ranks)]
    for n in sizes:
        d = os.path.join(data_root, f"ribosome_1400_n{n}")
        os.makedirs(d, exist_ok=True)
        sub = order[:n]
        for k in sub:
            shutil.copyfile(os.path.join(allg, f"particle_{k}.mrc"), os.path.join(d, f"particle_{k}.mrc"))
        np.save(os.path.join(d, "start_R.npy"), np.tile(np.eye(3), (n, 1, 1)))
        json.dump(dict(source=f"{SOURCE_1400}/top_1400_particles_mrc", particles=sub, D=rp.D, apix=rp.APIX, mask="../ribosome_bin2_wedge_mask_61.mrc",
                       start="identity", binning="Fourier crop 192 -> 96, central 61^3",
                       subset=f"the first {n} of the seeded permutation (seed {SEED}); halves by position parity"),
                  open(os.path.join(d, "manifest.json"), "w"), indent=1)
    res.update(n=len(ranks), sizes=sizes, seconds=round(time.time() - t0),
               first_of_permutation=order[:10])
    if scratch:
        shutil.copyfile(os.path.join(config.get("data"), "ribosome_bin2_wedge_mask_61.mrc"), os.path.join(data_root, "ribosome_bin2_wedge_mask_61.mrc"))
    (out / "prep.json").write_text(json.dumps(res, indent=1))
    print(f"prepared {len(ranks)} particles, subsets {sizes} [{res['seconds']} s]; output -> {out}", flush=True)


if __name__ == "__main__":
    main()
