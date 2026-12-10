#!/usr/bin/env python3
"""Prepares GroEL for alignment with rotations and shifts, each label (class) as its own set.

Input: the GroEL folder under the setting `source_data` (read only); output under the setting `data`. The 32^3 box is kept
(the pipeline handles even boxes).

  sets      label 0 (GroEL14/GroES7, 572 particles) -> groel_label0_prep; label 1 (GroEL14, 214) -> groel_label1_prep;
            particles z-scored as the GroEL data-set spec loads them
  centre    per label, the centre of the squared low-passed (LP = 42 A at 12 A per voxel, i.e. shell 32 x 12 / 42 = 9.1 of the 32^3 box) label
            average is moved to the real-space rotation centre (D-1)/2 = 15.5 by a Fourier (cyclic, sub-voxel) shift of every
            particle of the label: a cyclic shift changes no content, only where it sits against the rotation centre and the
            objective's sphere. The centre is measured again after the shift.
  masks     Q_i = G Q_m,i: each stored mask's fitted frame (data_prep.groel_mask, file stored_mask_Q.npy of its run folder, --fit-run) with
            its beam and measured-centre axes swapped by G; where that is more than 10 deg (beam) or 15 deg (tilt axis) from
            the particle's own data fit Q_f,i (file fitted_Q.npy), Q_f,i is used instead. One wedge for all, of HALF_ANGLE 66 deg
            (the size of the stored masks): groel_wedge_mask_32_66deg.mrc (centred at D//2, radius D/2 - 1);
            pipelines.real_data passes the manifest's half angle to the objective (RunSettings.half_angle).
  turned back p_i = rotate(a_i, Q_i^T) (order 3; pull convention about (D-1)/2), start pose R0_i = Q_i: rotate(p_i, Q_i) is the
            re-centred particle and the objective's mask at R0_i is W(Q_i xi), its corrected mask.
  checks    the centre after the shift; the round trip rotate(p_i, Q_i) (order 1, as the pipeline turns particles) against the
            re-centred particle, low-passed at 40, 24 and 21 A; the half-map Fourier shell correlation (FSC) at the start poses
            per label (k_selection.cutoff.k_of with the wedge file turned by Q_i).

    python -m sfsc_refine.data_prep.groel --fit-run=<the run folder sfsc-prep-groel-mask wrote>
Output: <data>/groel_label<0|1>_prep/ (particle_<num>.mrc, start_R.npy, manifest.json), <data>/groel_wedge_mask_32_66deg.mrc;
        a run folder groel-prep (provenance, groel_prep.json); <data> is config.get("data").
"""
import json
import os
import sys
import time

import numpy as np

from sfsc_refine import config
from sfsc_refine.data_prep import groel_mask as gmf
from sfsc_refine.data_prep import checks as rdc
from sfsc_refine.utils.errors import program

OUT_DATA = config.get("data")
HALF_ANGLE, APIX, LP = 66.0, 12.0, 42.0   # pixel size 12 A per voxel; LP = 42 A is shell 32 x 12 / 42 = 9.1 of the 32^3 box
G = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0.]])


def centre(avg, D):
    v = rdc.lowpass(avg, D, APIX, LP)
    w = (v - np.median(v)) ** 2
    g = np.arange(D)
    return np.array([(w.sum(axis=tuple(j for j in range(3) if j != k)) * g).sum() / w.sum() for k in range(3)])


def shift(v, s):
    """Cyclic sub-voxel shift: content at x moves to x + s."""
    D = v.shape[0]
    k = np.fft.fftfreq(D)
    K0, K1, K2 = np.meshgrid(k, k, k, indexing="ij")
    ph = np.exp(-2j * np.pi * (K0 * s[0] + K1 * s[1] + K2 * s[2]))
    return np.fft.ifftn(np.fft.fftn(v) * ph).real


def wedge_file(D):
    g = np.arange(D) - D // 2
    Z, Y, X = np.meshgrid(g, g, g, indexing="ij")
    r = np.sqrt(Z ** 2 + Y ** 2 + X ** 2)
    return ((np.degrees(np.arctan2(np.abs(Z), np.abs(X))) <= HALF_ANGLE) & (r <= D / 2 - 1)).astype(np.float32)


def turn(v, R, order):
    from scipy.ndimage import affine_transform
    c = (np.array(v.shape) - 1) / 2.0
    return affine_transform(v, R, offset=c - R @ c, order=order, mode="constant", cval=0.0, prefilter=order > 1)


from sfsc_refine.utils.cli import Options                       # noqa: E402

# every option main reads (tests/cpu/test_cli.py checks this); anything else stops the program
OPTIONS = Options(values=("fit-run",),
                  prog="sfsc-prep-groel")


@program
def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    OPTIONS.check()                           # stops on an unknown or malformed option
    from sfsc_refine.objective import shell_sfsc as oc
    from sfsc_refine.utils import provenance as provenance
    from sfsc_refine.utils import paths as runs
    from sfsc_refine.k_selection import cutoff as c1b
    fit = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--fit-run=")]
    if len(fit) != 1:
        raise SystemExit("--fit-run=RUN is needed: the run folder that sfsc-prep-groel-mask wrote (stored_mask_Q.npy, fitted_Q.npy)")
    fit_run = fit[0]
    provenance.require_clean_tree(False)
    out, _ = oc.run_folder("groel-prep")
    oc.write_provenance(str(out), [config.package_file(__file__), "data_prep/groel_mask.py"], dict(fit_run=fit_run, half_angle=HALF_ANGLE, lowpass_A=LP))
    t0 = time.time()
    cfg = json.load(open(os.path.join(gmf.G_DIR, "data_config.json")))
    names = [os.path.basename(r["subtomogram"]) for r in cfg]
    lab = np.array([r["cluster_label"] for r in cfg])
    P = np.stack([rdc.read_mrc(os.path.join(gmf.G_DIR, "all_rotated_mrc", f)) for f in names]).astype(np.float64)
    P = (P - P.mean(axis=(1, 2, 3), keepdims=True)) / P.std(axis=(1, 2, 3), keepdims=True)
    n, D = P.shape[:2]
    Qm = np.load(runs.RESULTS_HOME / fit_run / "stored_mask_Q.npy")
    Qf = np.load(runs.RESULTS_HOME / fit_run / "fitted_Q.npy")
    Qc = np.einsum("ij,njk->nik", G, Qm)
    far = (gmf.line_angle(Qc[:, 0], Qf[:, 0]) > 10) | (gmf.line_angle(Qc[:, 1], Qf[:, 1]) > 15)
    Q = np.where(far[:, None, None], Qf, Qc)
    W = wedge_file(D)
    rdc.write_mrc(os.path.join(OUT_DATA, "groel_wedge_mask_32_66deg.mrc"), W, APIX)
    c0 = (D - 1) / 2.0
    sph = (np.sum((np.stack(np.meshgrid(*(np.arange(D) - c0,) * 3, indexing="ij"))) ** 2, 0) <= 14 ** 2)
    res = dict(corrected_from_stored=int((~far).sum()), from_data_fit=int(far.sum()))
    for l in (0, 1):
        idx = np.flatnonzero(lab == l)
        before = centre(P[idx].mean(0), D)
        s = c0 - before
        A = np.stack([shift(P[i], s) for i in idx])
        after = centre(A.mean(0), D)
        d = os.path.join(OUT_DATA, f"groel_label{l}_prep")
        os.makedirs(d, exist_ok=True)
        rt = {40: [], 24: [], 21: []}
        nums = []
        for j, i in enumerate(idx):
            p = turn(A[j], Q[i].T, 3)
            b = turn(p, Q[i], 1)
            for lp in rt:
                x, y = rdc.lowpass(A[j], D, APIX, lp), rdc.lowpass(b, D, APIX, lp)
                rt[lp].append(float(np.corrcoef(x[sph], y[sph])[0, 1]))
            k = rdc.num(names[i])
            rdc.write_mrc(os.path.join(d, f"particle_{k}.mrc"), p.astype(np.float32), APIX)
            nums.append(k)
        np.save(os.path.join(d, "start_R.npy"), Q[idx])
        json.dump(dict(source=gmf.G_DIR, label=l, name={0: "GroEL14/GroES7", 1: "GroEL14"}[l], particles=nums, D=D, apix=APIX,
                       half_angle=HALF_ANGLE, mask="../groel_wedge_mask_32_66deg.mrc",
                       centre_before=[round(float(x), 3) for x in before], shift=[round(float(x), 3) for x in s],
                       centre_after=[round(float(x), 3) for x in after],
                       q_source=["data fit" if far[i] else "stored mask, corrected" for i in idx],
                       start="start_R.npy (Q_i: W(Q_i xi) = the particle's corrected mask)", turned_back="p_i = rotate(a_i, Q_i^T), order 3"),
                  open(os.path.join(d, "manifest.json"), "w"), indent=1)
        Pp = np.stack([rdc.read_mrc(os.path.join(d, f"particle_{k}.mrc")) for k in nums])
        K, f = c1b.k_of(Pp, W, Q[idx])
        res[f"label{l}"] = dict(n=len(idx), centre_before=[round(float(x), 2) for x in before], centre_after=[round(float(x), 2) for x in after],
                                round_trip_corr_median={f"{k}A": round(float(np.median(v)), 4) for k, v in rt.items()},
                                round_trip_corr_min={f"{k}A": round(float(np.min(v)), 4) for k, v in rt.items()},
                                start_K=int(K), start_fsc_0143_A=rdc.res_at(np.asarray(f)[1:], D, APIX, 0.143), start_fsc=[round(float(x), 4) for x in f])
        print(f"label {l}: {json.dumps({k: v for k, v in res[f'label{l}'].items() if k != 'start_fsc'})} [{time.time() - t0:.0f} s]", flush=True)
    (out / "groel_prep.json").write_text(json.dumps(res, indent=1))
    print(f"output -> {out}")


if __name__ == "__main__":
    main()
