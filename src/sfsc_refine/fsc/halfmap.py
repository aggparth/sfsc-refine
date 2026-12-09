#!/usr/bin/env python3
"""Gold-standard half-map FSC helpers: the honest score for an alignment run.

The optimiser's own objective (SFSC) is computed on the very particles being aligned, so it rises when the optimiser fits noise.
Measured examples:

  * 40-degree cluster 4: a greedy line search reached a HIGHER SFSC (24.6215) than a weaker configuration (24.4511) while
    recovering essentially no pose information (0.05 deg against 12.66 deg of a 36.27 deg spread).
  * Calibrating against the run whose pose recovery WAS confirmed, genuine alignment buys about 0.158 SFSC per degree. On the
    10-degree set the first accepted step bought 0.588 SFSC per degree -- 3.7x the honest rate -- and recovered nothing. With only
    9.21 deg of true spread there, noise fitting is simply a better deal than alignment, so SFSC actively misleads.

The standard remedy is used: split the particles into two disjoint halves, align each half using ONLY its own data, reconstruct a
map from each, and score the Fourier shell correlation (FSC) BETWEEN the two maps. Noise in one half cannot correlate with noise
in the other, so overfitting cannot inflate it.

Because the SFSC objective is invariant to a global rotation, two independently aligned halves can settle in different global
frames. That is removed by a rigid search before computing the FSC -- the three rotation and three shift parameters cannot
manufacture shell correlation, they can only undo the frame ambiguity.

Provided:
  soft_sphere(D, frac_in=0.40, frac_out=0.48)   smooth spherical envelope, so the FSC is not dominated by box corners
  masked_corr(A, B, m)                          correlation of two maps inside a mask
  fsc_curve(A, B, mask)                         FSC per shell (rounded radius, 0 .. D//2), shells of the first 0.143 / 0.5 crossings
  shift_volume(vol, s), best_shift(ref, vol, mask)   sub-voxel shift by a Fourier phase ramp, and the shift maximising the masked
                                                correlation; with the rotation search of fsc.volume these form the rigid
                                                (rotation + shift) alignment used by fsc.register

Was: halfmap_score.py.
"""
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

# Guarded: when imported inside a benchmark cell, stdout is the harness's log
# tee, which has no reconfigure.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


def soft_sphere(D, frac_in=0.40, frac_out=0.48):
    """Smooth spherical envelope, so the FSC is not dominated by box corners."""
    c = D // 2
    ax = np.arange(D) - c
    r = np.sqrt(ax[:, None, None] ** 2 + ax[None, :, None] ** 2 + ax[None, None, :] ** 2)
    m = np.clip((frac_out * D - r) / (frac_out * D - frac_in * D), 0, 1)
    return (0.5 - 0.5 * np.cos(np.pi * m)).astype(np.float64)


def masked_corr(A, B, m):
    a = (A * m).ravel(); b = (B * m).ravel()
    a = a - a.mean(); b = b - b.mean()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / d) if d > 0 else 0.0


def fsc_curve(A, B, mask):
    """FSC per shell between two maps, plus the shells where it crosses 0.143 / 0.5."""
    D = A.shape[-1]
    FA = np.fft.fftshift(np.fft.fftn(A * mask))
    FB = np.fft.fftshift(np.fft.fftn(B * mask))
    c = D // 2
    ax = np.arange(D) - c
    rad = np.round(np.sqrt(ax[:, None, None] ** 2 + ax[None, :, None] ** 2
                           + ax[None, None, :] ** 2)).astype(int)
    nsh = D // 2 + 1
    fsc = np.zeros(nsh)
    for s in range(nsh):
        sel = rad == s
        num = np.real(np.sum(FA[sel] * np.conj(FB[sel])))
        den = np.sqrt(np.sum(np.abs(FA[sel]) ** 2) * np.sum(np.abs(FB[sel]) ** 2))
        fsc[s] = num / den if den > 0 else 0.0

    def res_at(thr):
        for s in range(1, nsh):
            if fsc[s] < thr:
                return s - 1
        return nsh - 1

    return fsc, res_at(0.143), res_at(0.5)


# Rigid (rotation + shift) alignment. A rotation-only registration compares a map offset from the true map by a voxel as it is:
# the 40-degree true map sits about 0.8 voxel from its particles on axis 1, and a rotation-only search then tilts the map by about
# 2.8 deg to make up for it (100 true-pose particles: FSC 0.143 at shell 20.05 rotation-only, 21.79 rigid). Six parameters
# still cannot create shell correlation.
FFT_WORKERS = 16


def shift_volume(vol, s):
    """vol moved by s voxels along the array axes (out(x) = vol(x - s)) as a Fourier phase ramp: periodic, exact for integer s."""
    import scipy.fft as sfft
    k = [np.fft.fftfreq(n) for n in vol.shape]
    ph = np.exp(-2j * np.pi * (s[0] * k[0][:, None, None] + s[1] * k[1][None, :, None] + s[2] * k[2][None, None, :]))
    return np.real(sfft.ifftn(sfft.fftn(vol, workers=FFT_WORKERS) * ph, workers=FFT_WORKERS))


def best_shift(ref, vol, mask, s0=None, search=1):
    """The shift s maximising masked_corr(ref, shift_volume(vol, s), mask). Without s0: the integer peak of the cross-correlation
    of ref * mask with vol, the best integer within +-search of it by exact masked correlation, then Nelder-Mead on the
    sub-voxel phase-ramp shift (simplex 0.5 voxel); with s0: Nelder-Mead from s0 (simplex 0.1 voxel). Returns (s, corr)."""
    import scipy.fft as sfft
    from scipy.optimize import minimize
    D = np.array(vol.shape)
    if s0 is None:
        cc = np.real(sfft.ifftn(sfft.fftn(ref * mask, workers=FFT_WORKERS) * np.conj(sfft.fftn(vol, workers=FFT_WORKERS)), workers=FFT_WORKERS))
        p = np.array(np.unravel_index(np.argmax(cc), cc.shape))
        base = np.where(p > D // 2, p - D, p)
        best = (-2.0, base)
        r = range(-search, search + 1)
        for a in r:
            for b in r:
                for c in r:
                    t = base + (a, b, c)
                    v = masked_corr(ref, np.roll(vol, tuple(t), axis=(0, 1, 2)), mask)
                    if v > best[0]:
                        best = (v, t)
        x0 = best[1].astype(float)
    else:
        x0 = np.asarray(s0, dtype=float)
    Fv = sfft.fftn(vol, workers=FFT_WORKERS)
    k = [np.fft.fftfreq(n) for n in vol.shape]

    def f(s):
        ph = np.exp(-2j * np.pi * (s[0] * k[0][:, None, None] + s[1] * k[1][None, :, None] + s[2] * k[2][None, None, :]))
        return -masked_corr(ref, np.real(sfft.ifftn(Fv * ph, workers=FFT_WORKERS)), mask)

    sim = np.vstack([x0, x0 + np.diag([0.5, 0.5, 0.5]) * (1 if s0 is None else 0.2)])
    res = minimize(f, x0, method="Nelder-Mead", options=dict(initial_simplex=sim, xatol=1e-3, fatol=1e-9, maxiter=400))
    return np.asarray(res.x), float(-res.fun)
