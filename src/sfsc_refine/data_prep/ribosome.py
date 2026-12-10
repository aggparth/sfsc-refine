#!/usr/bin/env python3
"""Prepares the two ribosome sets (unaligned and aligned), binned by 2, for alignment with rotations and shifts.

Inputs are under the setting `source_data` (read only); outputs go to the setting `data`.

  unaligned   original_500 (192^3 .em volumes, the original-orientation ribosomes, 2.62 A per voxel): binned by Fourier cropping
              to 96^3 (5.24 A), then the central 61^3 (a 122^3 field of view at the original sampling; the particle centre
              96 -> 48 -> 30, the box centre). One wedge for all (+/-60 deg about array axis 1): wedge_mask_61.mrc, the analytic
              mask of geometry.wedge_masks (measured where atan2(|xi_0|, |xi_2|) <= 60 deg) at D = 61, radius 30.5. The start
              pose is the identity.
  aligned     Pre-Aligned_Ribosome_Data (122^3, each with its own mask): binned by Fourier cropping to 61^3 (the particle
              centre 61 -> 30.5: a common offset of half a voxel, 2.6 A, that the shifts absorb); each mask's central 61^3.
              Each mask is a rotated wedge, M_i(xi) = W(Q_i xi), with Q_i fitted (below). The particle is turned back to its own
              original frame, p_i = rotate(a_i, Q_i^T) (order 3), where all particles share the one wedge W, and the start pose
              is R0_i = Q_i: rotate(p_i, Q_i) is the aligned particle again and the objective's mask at R0_i, W(Q_i xi), is its
              own mask. The objective (one wedge turned by each pose) therefore uses each particle's own mask. rotate is the
              pull convention of objective.shell_sfsc.rotate_volume, output(o) = input(R (o - c) + c), c = (D - 1) / 2; masks
              are turned the same way.
  fit of Q_i  the zeros of M_i inside 2 <= |xi| <= 30: the eigenvectors of their scatter matrix give the wedge's axes (the
              weakest is the measured direction xi_2 of W's frame; of the other two, the one that fits better is the beam
              xi_0); then a local search of +/-4 deg (2-deg steps) and +/-1 deg (0.5-deg steps) maximising the voxel agreement
              with W(Q xi). Reported per mask: agreement and intersection over union (IoU) of the measured region.

Checks (written to the manifest and the run's JSON): the fits' IoU; each turned-back particle turned by Q_i (order 1, as the
pipeline does) against the binned aligned particle (correlation within the sphere); the half-map Fourier shell correlation
(FSC) at the start poses (unaligned: identity; aligned: Q_i), each half the mask-weighted average with the common wedge turned
by its pose (fsc.wedge_average, through k_selection.cutoff.k_of), so the aligned set gives back its own FSC.

    python -m sfsc_refine.data_prep.ribosome [--n=N --scratch=DIR: smoke test]
Output: <data>/ribosome_unaligned_bin2/ and <data>/ribosome_aligned_bin2/ (particle_<num>.mrc, start_R.npy, manifest.json),
        <data>/ribosome_bin2_wedge_mask_61.mrc; a run folder ribosome-prep (provenance, checks, ribosome_prep.json)
        (<data> is config.get("data")).
"""
import json
import os
import sys
import time

import numpy as np

from sfsc_refine import config
from sfsc_refine.data_prep import checks as rdc
from sfsc_refine.utils.errors import UserError, program

OUT_DATA = config.get("data")
D = 61
APIX = 5.24
HALF_ANGLE = 60.0


def fourier_crop(v, n):
    """v binned to n^3 by keeping the central n^3 of its centred transform (n odd: frequencies -(n-1)/2 .. (n-1)/2)."""
    F = np.fft.fftshift(np.fft.fftn(v.astype(np.float64)))
    c = v.shape[0] // 2
    s = c - n // 2
    Fc = F[s:s + n, s:s + n, s:s + n]
    return np.fft.ifftn(np.fft.ifftshift(Fc)).real * (n / v.shape[0]) ** 3


def normalise(v):
    return ((v - v.mean()) / (v.std() + 1e-12)).astype(np.float32)


def grid(n):
    g = np.arange(n) - n // 2
    Z, Y, X = np.meshgrid(g, g, g, indexing="ij")
    return np.stack([Z, Y, X]).reshape(3, -1).astype(np.float64)


XI = grid(D)
RAD = np.sqrt((XI ** 2).sum(0))
BAND = (RAD >= 2) & (RAD <= (D - 1) / 2)


def wedge(Q, xi=XI):
    """W(Q xi): measured where atan2(|eta_0|, |eta_2|) <= HALF_ANGLE (geometry.wedge_masks' analytic wedge), eta = Q xi."""
    e = Q @ xi
    return np.degrees(np.arctan2(np.abs(e[0]), np.abs(e[2]))) <= HALF_ANGLE + 1e-9


def wedge_file():
    return (wedge(np.eye(3)) & (RAD <= D / 2)).reshape((D,) * 3).astype(np.float32)


def rotvec(w):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.radians(w)).as_matrix()


def fit_Q(M):
    """Q with W(Q xi) ~ M on the band (docstring)."""
    m = M.reshape(-1)[BAND].astype(bool)
    xi = XI[:, BAND]
    z = xi[:, ~m]
    S = z @ z.T
    _, V = np.linalg.eigh(S)                                  # ascending: V[:, 0] the measured direction
    best = None
    for b, t in ((V[:, 2], V[:, 1]), (V[:, 1], V[:, 2])):
        c = V[:, 0]
        Q = np.stack([b, t, c])
        if np.linalg.det(Q) < 0:
            Q[1] = -Q[1]
        a = float((wedge(Q, xi) == m).mean())
        if best is None or a > best[0]:
            best = (a, Q)
    a, Q = best
    for span, step in ((4.0, 2.0), (1.0, 0.5)):              # each level centred on the best so far
        ax = np.arange(-span, span + 1e-9, step)
        Q0, best_a, best_Q = Q, a, Q
        for w0 in ax:
            for w1 in ax:
                for w2 in ax:
                    Qc = Q0 @ rotvec([w0, w1, w2])
                    ac = float((wedge(Qc, xi) == m).mean())
                    if ac > best_a:
                        best_a, best_Q = ac, Qc
        a, Q = best_a, best_Q
    w = wedge(Q, xi)
    iou = float((w & m).sum() / max((w | m).sum(), 1))
    return Q, a, iou


def turn(v, R, order):
    from scipy.ndimage import affine_transform
    c = (np.array(v.shape) - 1) / 2.0
    return affine_transform(v, R, offset=c - R @ c, order=order, mode="constant", cval=0.0, prefilter=order > 1)


def write(path, v):
    rdc.write_mrc(path, v, APIX)


from sfsc_refine.utils.cli import Options                       # noqa: E402

# every option main reads (tests/cpu/test_cli.py checks this); anything else stops the program
OPTIONS = Options(values=("scratch", "n"),
                  prog="sfsc-prep-ribosome")


@program
def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    OPTIONS.check()                           # stops on an unknown or malformed option
    from sfsc_refine.objective import shell_sfsc as oc
    from sfsc_refine.utils import provenance as provenance
    args = dict(a.lstrip("-").split("=", 1) for a in sys.argv[1:] if "=" in a)
    scratch = args.get("scratch")
    n_lim = int(args["n"]) if "n" in args else None
    if not (n_lim is None or scratch):
        raise UserError("--n is for smoke tests only")
    provenance.require_clean_tree(scratch is not None)
    out, _ = oc.run_folder("ribosome-prep", scratch=scratch)
    data_root = os.path.join(scratch, "DATA") if scratch else OUT_DATA
    if not scratch:
        oc.write_provenance(str(out), [config.package_file(__file__), "data_prep/checks.py"], dict(D=D, apix=APIX, half_angle=HALF_ANGLE))
    t0 = time.time()
    W = wedge_file()
    os.makedirs(data_root, exist_ok=True)
    write(os.path.join(data_root, "ribosome_bin2_wedge_mask_61.mrc"), W)
    res = {}
    # unaligned
    ud = os.path.join(data_root, "ribosome_unaligned_bin2")
    os.makedirs(ud, exist_ok=True)
    op = sorted((os.path.join(rdc.ORIG, f) for f in os.listdir(rdc.ORIG)), key=rdc.num)[:n_lim]
    nums = []
    for f in op:
        v = fourier_crop(rdc.read_em(f), 96)
        v = v[48 - 30:48 + 31, 48 - 30:48 + 31, 48 - 30:48 + 31]
        write(os.path.join(ud, f"particle_{rdc.num(f)}.mrc"), normalise(v))
        nums.append(rdc.num(f))
    np.save(os.path.join(ud, "start_R.npy"), np.tile(np.eye(3), (len(nums), 1, 1)))
    json.dump(dict(source=rdc.ORIG, particles=nums, D=D, apix=APIX, mask="../ribosome_bin2_wedge_mask_61.mrc", start="identity",
                   binning="Fourier crop 192 -> 96, central 61^3"), open(os.path.join(ud, "manifest.json"), "w"), indent=1)
    print(f"unaligned: {len(nums)} particles [{time.time() - t0:.0f} s]", flush=True)
    # aligned
    ad = os.path.join(data_root, "ribosome_aligned_bin2")
    os.makedirs(ad, exist_ok=True)
    rp = sorted((os.path.join(rdc.RIBO_P, f) for f in os.listdir(rdc.RIBO_P)), key=rdc.num)[:n_lim]
    Qs, fits, back, anums = [], [], [], []
    sph = (RAD <= (D - 1) / 2 - 2).reshape((D,) * 3)
    for f in rp:
        k = rdc.num(f)
        a = normalise(fourier_crop(rdc.read_mrc(f), D))
        Mfull = rdc.read_mrc(os.path.join(rdc.RIBO_M, f"mask_{k}.mrc")) >= 0.5
        s = Mfull.shape[0] // 2 - D // 2
        M = Mfull[s:s + D, s:s + D, s:s + D]
        Q, agree, iou = fit_Q(M)
        p = turn(a, Q.T, 3)
        b = turn(p, Q, 1)
        back.append(float(np.corrcoef(a[sph], b[sph])[0, 1]))
        write(os.path.join(ad, f"particle_{k}.mrc"), p.astype(np.float32))
        Qs.append(Q); fits.append(dict(num=k, agreement=agree, iou=iou)); anums.append(k)
    np.save(os.path.join(ad, "start_R.npy"), np.array(Qs))
    json.dump(dict(source=rdc.RIBO_P, masks=rdc.RIBO_M, particles=anums, D=D, apix=APIX, mask="../ribosome_bin2_wedge_mask_61.mrc",
                   start="start_R.npy (Q_i: W(Q_i xi) = the particle's own mask)", binning="Fourier crop 122 -> 61",
                   turned_back="p_i = rotate(a_i, Q_i^T), order 3", fits=fits), open(os.path.join(ad, "manifest.json"), "w"), indent=1)
    iou = np.array([x["iou"] for x in fits])
    res["fit"] = dict(n=len(fits), iou_median=round(float(np.median(iou)), 4), iou_min=round(float(iou.min()), 4),
                      iou_below_0_95=int((iou < 0.95).sum()), agreement_median=round(float(np.median([x["agreement"] for x in fits])), 4))
    res["turn_back_and_forth_corr"] = dict(median=round(float(np.median(back)), 4), min=round(float(np.min(back)), 4))
    print(f"aligned: {len(anums)} particles; fit {res['fit']}; back-and-forth {res['turn_back_and_forth_corr']} [{time.time() - t0:.0f} s]", flush=True)
    # half-map FSC at the start poses, with the K rule's own code
    from sfsc_refine.k_selection import cutoff as c1b
    for name, dd in (("unaligned", ud), ("aligned", ad)):
        nums_ = json.load(open(os.path.join(dd, "manifest.json")))["particles"]
        P = np.stack([rdc.read_mrc(os.path.join(dd, f"particle_{k}.mrc")) for k in nums_])
        R0 = np.load(os.path.join(dd, "start_R.npy"))
        K, f = c1b.k_of(P, W, R0)
        res[f"start_{name}"] = dict(K=int(K), fsc=[round(float(x), 4) for x in f], res_0143_A=rdc.res_at(np.asarray(f)[1:], D, APIX, 0.143))
        print(f"{name}: K at the start poses {K}; FSC 0.143 at {res[f'start_{name}']['res_0143_A']} A", flush=True)
    res["seconds"] = round(time.time() - t0)
    (out / "ribosome_prep.json").write_text(json.dumps(res, indent=1))
    print(f"output -> {out}")


if __name__ == "__main__":
    main()
