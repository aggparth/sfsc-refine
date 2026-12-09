#!/usr/bin/env python3
"""Map-based scoring helpers for real-data alignments: half-map sums, averages, and rigid registration of two maps.

Real data has no ground truth, so alignments are scored through maps. A set's box and voxel size come from its manifest
(ribosome 61^3 at 5.24 Å, GroEL 32^3 at 12 Å).

Sums and averages. `half_sums(P, mask, R, tau)` returns, for one half of the particles, the particles moved by
R (tau - mean tau), rotated with their masks (objective.shell_sfsc.rotate_set) and Fourier transformed:
  s   the sum of each particle's Fourier coefficients where its rotated mask is >= 0.5
  m   the number of particles covering each Fourier voxel
  n   the number of particles
`average(S, how, lam=None)` turns (s, m, n) into a real-space map:
  divide  s / m where m >= 1 (fsc.wedge_average.wedge_average, the standard wedge-compensated average)
  sum     s / n (no division by coverage; no free parameter)
  other   s / (m + lambda(shell)), lambda = n_h (1 - f) / f with f the half-map FSC (Fourier shell correlation) of the sum
          average clipped to [1e-3, 0.999]: the Wiener choice for a voxel covered by m particles
The divide average penalises methods that move particles away from a shared wedge; the scoring in `relion.score` records
both divide and sum. The Wiener form is not scored: it damps the high
shells about a thousandfold relative to the low ones, so the soft real-space sphere of the FSC carries low-frequency signal,
shared by the halves, into every shell, and the masked FSC is invalid.

Registration. `register(A, B, K)` registers map B onto map A (fsc.register.register_rigid: rotation search, shift, refinement)
and returns a dict with the rotation H, the shift s, the correlation and the angle of H; `move(vol, reg)` applies that transform
to a map. In the gold-standard score (relion.score) half B is registered onto half A on the sum maps, that one transform is
applied to B of every average, and the FSC of A and the moved B is taken inside the soft sphere (fsc.halfmap.fsc_curve); the resolution is read
at the first 0.143 crossing. For the score against a reference, the full map (A + moved B) is registered onto a reference map on
the sum maps and the transform is applied to every average.

Was: real_score.py.
"""

import numpy as np

from sfsc_refine.fsc import wedge_average as fa                  # before any output redirection: it reconfigures stdout on import


def register(A, B, K):
    """B onto A (fsc.register.register_rigid): dict with the rotation H (list), shift s, corr, H_deg."""
    from sfsc_refine.fsc import volume as fm
    from sfsc_refine.fsc import register as mt
    if mt.SPH is not None and mt.SPH.shape != A.shape:    # mt.sph() keeps the first box's sphere; sets differ (GroEL 32, ribosome 61)
        mt.SPH = None                                      # so reset it when the box changes
    H, s, corr, _, _ = mt.register_rigid(fm, A, B, K, None)
    return dict(H=np.asarray(H).tolist(), s=[float(x) for x in s], corr=float(corr), H_deg=mt.angle_deg(H))


def move(vol, reg):
    from sfsc_refine.fsc import volume as fm
    from sfsc_refine.fsc import halfmap as hs
    return hs.shift_volume(fm.rotate_volume(vol, np.asarray(reg["H"])), np.asarray(reg["s"]))


def half_sums(P, mask, R, tau):
    """(s, m, n) of one half: the masked Fourier sums and the coverage, from the particles moved by R (tau - mean tau)."""
    import cupy as cp
    from sfsc_refine.objective import shell_sfsc as oc
    from sfsc_refine.optimise import trans_align as ta
    t = tau - tau.mean(0)
    Ps = ta.shift_volumes(P, np.einsum("nij,nj->ni", R, t))
    Prot, Mrot = oc.rotate_set(Ps, mask, R, "constant")
    s = cp.zeros(P.shape[1:], dtype=cp.complex128)
    m = cp.zeros(P.shape[1:], dtype=cp.float64)
    for j in range(len(P)):
        F = cp.fft.fftshift(cp.fft.fftn(cp.asarray(Prot[j], dtype=cp.float64)))
        Mj = cp.asarray(Mrot[j] >= 0.5)
        s += cp.where(Mj, F, 0)
        m += Mj
    out = (cp.asnumpy(s), cp.asnumpy(m), len(P))
    cp.get_default_memory_pool().free_all_blocks()
    return out


def shell_index(D):
    g = np.arange(D) - D // 2
    return np.rint(np.sqrt(sum(a ** 2 for a in np.meshgrid(g, g, g, indexing="ij")))).astype(int)


def average(S, how, lam=None):
    s, m, n = S
    if how == "divide":
        mu = np.where(m >= 1, s / np.maximum(m, 1), 0)
    elif how == "sum":
        mu = s / n
    else:
        mu = s / (m + lam[np.minimum(shell_index(s.shape[0]), len(lam) - 1)])
    return np.real(np.fft.ifftn(np.fft.ifftshift(mu)))
