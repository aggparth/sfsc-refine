#!/usr/bin/env python3
"""Wedge-weighted Fourier average of rotated particles.

`wedge_average(P, mask, R, idx, how="divide")` is the reconstruction used to score a set of poses: each particle P[i], i in idx,
is rotated by R[i] together with its wedge mask, Fourier transformed, and the coefficients are summed where the rotated mask
is >= 0.5:

  s = sum_i M_i F_i      m = sum_i M_i (the number of particles covering each Fourier voxel)
  how="divide"   mu = s / m where m >= 1, else 0 (the standard missing-wedge-compensated subtomogram average)
  how="sum"      mu = s / n, n = len(idx), no division by coverage (the "sum" average of fsc.averages.average)

mu is transformed back to real space. The module reconfigures stdout to line buffering and sets MPLBACKEND=Agg (if unset) on
import, so import it before any log tee.

A half-map FSC from one joint alignment of all particles (even-indexed against odd-indexed particles under the same run's poses)
is NOT gold-standard: noise fitted by the optimiser is common to both halves and inflates the curve. Gold-standard scores use
halves aligned independently (`relion.score`, `fsc.averages`).
"""
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
sys.stdout.reconfigure(line_buffering=True)

from sfsc_refine.fsc import halfmap as hs          # imported before the log tee (it touches stdout)
from sfsc_refine.objective import shell_sfsc as oc


def wedge_average(P, mask, R, idx, how="divide"):
    """Average of P[idx] rotated by R[idx] with their masks. s = sum of each particle's Fourier coefficients where its rotated
    mask is >= 0.5, m = number of particles covering each Fourier voxel. how="divide" (default): s / m where m >= 1, else 0.
    how="sum": s / n, n = len(idx), no division by coverage, as the "sum" of fsc.averages.average."""
    import cupy as cp
    if how not in ("divide", "sum"):
        raise ValueError(f"how={how!r}: divide or sum")
    Prot, Mrot = oc.rotate_set(P[idx], mask, R[idx], "constant")
    s = cp.zeros(P.shape[1:], dtype=cp.complex128)
    m = cp.zeros(P.shape[1:], dtype=cp.float64)
    for j in range(len(idx)):
        F = cp.fft.fftshift(cp.fft.fftn(cp.asarray(Prot[j], dtype=cp.float64)))
        Mj = cp.asarray(Mrot[j] >= 0.5)
        s += cp.where(Mj, F, 0); m += Mj
    mu = s / len(idx) if how == "sum" else cp.where(m >= 1, s / cp.maximum(m, 1), 0)
    return cp.asnumpy(cp.real(cp.fft.ifftn(cp.fft.ifftshift(mu))))
