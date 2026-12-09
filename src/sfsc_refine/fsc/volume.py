"""Volume helpers for registering half-maps: rotation, low-pass filtering and rotation search.

Pure NumPy/SciPy. These run once per registration, not per optimiser iteration, so there is no GPU version.

Conventions:
  * Pull convention: a pose R acts on a volume as w(x) = u(R x), x centred at the box centre.
  * Poses change by right multiplication R -> R exp([w]x), w a body-frame 3-vector (radians).
  * exp([w]x) == scipy Rotation.from_rotvec(w).as_matrix().
  * Shells r = 0..45 for a 91^3 box; shell 0 is never used in the objective.

Contents (gold-standard halves)
  rotate_volume(vol, H)            rotate a volume about the box centre, cubic spline interpolation
  lowpass(vol, shell, edge)        raised-cosine low-pass filter
  register_rotation(ref, mov, ...) rotation H maximising the correlation of mov(H x) with ref(x); used to put an independently
                                   aligned half in the other half's frame

Was: freq_marching/freq_marching_utils.py.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


# =====================================================================================
# Gold-standard halves: rotate, low-pass, register
# =====================================================================================
def rotate_volume(vol: np.ndarray, H: np.ndarray, order: int = 3, coeffs: np.ndarray | None = None) -> np.ndarray:
    """Pull convention about the box centre: out(x) = vol(H x). rotate(rotate(v, A), B) == rotate(v, A @ B)."""
    D = vol.shape[0]
    c = (D - 1) / 2.0
    g = np.indices(vol.shape, dtype=float).reshape(3, -1) - c
    pts = H @ g + c
    if order > 1 and coeffs is None:
        coeffs = spline_filter(vol, order=order)
    src = coeffs if order > 1 else vol
    return map_coordinates(src, pts, order=order, prefilter=False, mode="constant").reshape(vol.shape)


def lowpass(vol: np.ndarray, shell: float, edge: float = 2.0) -> np.ndarray:
    """Raised-cosine low-pass: 1 below `shell`, 0 above `shell + edge` (shell index = |frequency| * D)."""
    D = vol.shape[0]
    k = np.fft.fftfreq(D) * D
    kx, ky, kz = np.meshgrid(k, k, k, indexing="ij")
    rad = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    t = np.clip((rad - shell) / edge, 0, 1)
    return np.real(np.fft.ifftn(np.fft.fftn(vol) * (0.5 + 0.5 * np.cos(np.pi * t))))


def _bin(vol: np.ndarray, f: int) -> np.ndarray:
    if f == 1:
        return vol
    D = (vol.shape[0] // f) * f
    v = vol[:D, :D, :D]
    return v.reshape(D // f, f, D // f, f, D // f, f).mean(axis=(1, 3, 5))


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def register_rotation(ref: np.ndarray, mov: np.ndarray, n_coarse: int = 4000, bin_factor: int = 2,
                      coarse_shell: float = 5.0, fine_shell: float | None = None, n_refine: int = 3,
                      seed: int = 0, refine_bin: int = 1, H_init: np.ndarray | None = None,
                      return_all: bool = False):
    """Find H in SO(3) maximising the correlation of mov(H x) with ref(x).

    Two-level search: (1) n_coarse deterministic random rotations on binned, strongly low-passed maps
    (wide capture basin, cheap); (2) Nelder-Mead refinement of the best n_refine candidates over a body-frame
    rotation vector, H = H0 exp([w]x), on less filtered maps.
    Use for gold-standard halves: ref = even-half average, mov = odd-half average; then
    apply_registration(R_odd, H) puts the odd half in the even half's gauge.
    Caveat: a molecule with (near-)symmetry has several equally good H; inspect the top candidates.
    Settings measured on a synthetic 91^3 molecule with noisy half-maps (noise std = 3x signal std),
    worst-case gauge offset 180 deg, single CPU process:
      bin_factor=2, refine_bin=2                         -> error 1.7 deg, 136 s  (too coarse for merging)
      bin_factor=2, refine_bin=1, fine_shell=20, n_refine=1 -> error 0.09 deg, 154 s (recommended)
      same, with H_init 3 deg from the answer              -> error 0.08 deg,  25 s
    On later calls pass H_init (the previous H) to skip the coarse search; the gauge of an
    independently aligned half moves little between successive registrations.
    Returns (H, correlation at H on the refinement maps).
    return_all=True returns (H, corr, candidates), candidates = [(H_k, corr_k)] for every refined start, sorted by
    corr_k descending. A runner-up within ~0.005 of the best suggests pseudo-symmetry.
    n_refine = 1 can keep a flipped coarse candidate on a nearly symmetric particle; use n_refine >= 3 when
    H_init is None.
    """
    if H_init is not None:
        top = np.asarray(H_init, float)[None]
    else:
        rc, mc = lowpass(_bin(ref, bin_factor), coarse_shell), lowpass(_bin(mov, bin_factor), coarse_shell)
        mc_coef = spline_filter(mc, order=3)
        cands = np.concatenate([np.eye(3)[None], Rotation.random(n_coarse, random_state=seed).as_matrix()])
        scores = np.array([_ncc(rc, rotate_volume(mc, H, coeffs=mc_coef)) for H in cands])
        top = cands[np.argsort(scores)[::-1][:n_refine]]

    rb, mb = _bin(ref, refine_bin), _bin(mov, refine_bin)          # refine_bin=2 for 91^3 maps (speed)
    fs = fine_shell if fine_shell is not None else rb.shape[0] / 6   # shell index in the (binned) box
    rf, mf = lowpass(rb, fs), lowpass(mb, fs)
    mf_coef = spline_filter(mf, order=3)

    def neg(w, H0):
        return -_ncc(rf, rotate_volume(mf, H0 @ Rotation.from_rotvec(w).as_matrix(), coeffs=mf_coef))

    cands_out = []
    for H0 in top:
        res = minimize(neg, np.zeros(3), args=(H0,), method="Nelder-Mead",
                       options={"xatol": 1e-4, "fatol": 1e-7, "initial_simplex": 0.05 * np.vstack([np.zeros(3), np.eye(3)])})
        cands_out.append((H0 @ Rotation.from_rotvec(res.x).as_matrix(), float(-res.fun)))
    cands_out.sort(key=lambda hc: hc[1], reverse=True)
    best_H, best_c = cands_out[0]
    if return_all:
        return best_H, best_c, cands_out
    return best_H, best_c
