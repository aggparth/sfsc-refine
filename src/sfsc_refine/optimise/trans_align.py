#!/usr/bin/env python3
"""Helpers for the alignment with shifts: circular volume shifts, the standard variant, and EMAN2's shift convention.

  shift_volumes(P, d)  circular shift of each raw volume by d_i voxels (array axes) through its phase ramp: exact on the grid;
                       content moves by +d_i, f_i(x - d_i)
  BUGS                 the standard variant of the objective (`objective.gpu`, `objective.stream`): transport "fixed" and the
                       mean step removed;
                       `optimise.passes` runs it with translation=True
  eman2_shifts, eman2_shift_convention, EMAN2_FIXED   EMAN2's translations mapped to our shifts tau (voxels, reference-frame array
                       axes): the fixed, truth-free convention (axes reversed, signs +, as is), or the best fit to known shifts
  METHODS              names of the alignment methods of the data runs

The multi-pass loop that re-centres the particles between runs is `optimise.passes.passes`. A raw shift d = R tau undoes a
reference-frame shift tau.
"""

import numpy as np

BUGS = dict(transport="fixed", project_step=True)          # transport by exp(-eta/2), mean step removed


def shift_volumes(P, d):
    """P (n, D, D, D) real, d (n, 3) voxels along the array axes: f_i(x - d_i), circularly, via exp(-2 pi i k . d_i / D)."""
    P = np.asarray(P, dtype=np.float64)
    D = P.shape[-1]
    k = np.fft.fftfreq(D) * D                                # integer frequencies in numpy's order
    K = np.stack(np.meshgrid(k, k, k, indexing="ij"))
    out = np.empty_like(P)
    for i, (p, di) in enumerate(zip(P, np.asarray(d, dtype=np.float64))):
        ph = np.exp((-2j * np.pi / D) * np.tensordot(di, K, axes=1))
        out[i] = np.real(np.fft.ifftn(np.fft.fftn(p) * ph))
    return out


def eman2_shift_convention(R, t, tau_exp):
    """EMAN2's translations t (its x, y, z order and sign; applied before or after the rotation) mapped to our shifts tau
    (reference-frame array axes): every signed relabelling A (48) in three frames, tau = A t, R_i A t, R_i^T A t, scored by the
    median error against the reference shifts after removing the common shift (the gauge); the best is used and every score
    recorded, so a choice that differs between data sets is visible."""
    import itertools
    scores = []
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product((1, -1), repeat=3):
            A = np.eye(3)[list(perm)] * np.array(sg)[:, None]
            At = t @ A.T
            for frame, tau in (("as is", At), ("R", np.einsum("nij,nj->ni", R, At)), ("R^T", np.einsum("nji,nj->ni", R, At))):
                e = tau - tau_exp
                scores.append((float(np.median(np.linalg.norm(e - e.mean(0), axis=1))), list(perm), list(sg), frame, tau))
    scores.sort(key=lambda x: x[0])
    best = scores[0]
    conv = dict(perm=best[1], signs=best[2], frame=best[3], median_err_vox=best[0], next_median_err_vox=scores[1][0],
                all=[dict(perm=x[1], signs=x[2], frame=x[3], median_err_vox=x[0]) for x in scores])
    return best[4], conv


EMAN2_FIXED = dict(perm=[2, 1, 0], signs=[1, 1, 1], frame="as is")


def eman2_shifts(R, t, tau_exp=None, frame="fixed"):
    """EMAN2's translations t mapped to our shifts. frame="fixed" (the default): the fixed, truth-free convention EMAN2_FIXED
    (axes reversed, signs +, as is: tau = t[:, ::-1]), the one the fit chose on all 10 halves of 10 loc 10 and the one used
    wherever EMAN2 shifts are converted; tau_exp, when given, is used only to record the median shift error, never to choose.
    frame="fit": eman2_shift_convention, the convention that fits tau_exp best; on 20 loc 10 protein 1 (D2-symmetric) it chose
    'R^T' by a tie and gave EMAN2 a map 2.6 A coarser."""
    if frame == "fit":
        return eman2_shift_convention(R, t, tau_exp)
    if frame != "fixed":
        raise ValueError(f"frame={frame!r}: fit or fixed")
    tau = np.ascontiguousarray(np.asarray(t, dtype=np.float64)[:, ::-1])
    conv = dict(EMAN2_FIXED, rule="fixed (truth-free)")
    if tau_exp is not None:
        e = tau - tau_exp
        conv["median_err_vox"] = float(np.median(np.linalg.norm(e - e.mean(0), axis=1)))
    return tau, conv
