#!/usr/bin/env python3
"""Rigid registration (rotation and shift) of one map onto another, to put independently aligned half-maps in one frame.

The SFSC objective is invariant to a global rotation, so two independently aligned halves can settle in different frames; the
halves are registered on their averages before their Fourier shell correlation (FSC) is taken.

Provided:
  register(fm, ref, mov, K, H_prev)        rotation H of `mov` onto `ref` by fm.register_rotation (fsc.volume): coarse search
                                           when H_prev is None, else refinement from H_prev; returns (H, corr, candidates),
                                           every refined candidate with its angle from the best (a runner-up of nearly equal
                                           correlation suggests pseudo-symmetry)
  register_rigid(fm, ref, mov, K, H_prev)  the rotation as register(), then the shift s with
                                           shift_volume(rotate_volume(mov, H), s) ~ ref (fsc.halfmap.best_shift, soft sphere),
                                           then the rotation refined once more from H on mov moved by H s, and the shift
                                           refitted; returns (H, s, corr, candidates of the first registration, shift corr)
  sph(D), angle_deg(R)                     the soft sphere of box D (built once per box size, in SPHERES), and the angle of a rotation
K is the number of shells in use; the registration low-passes the maps at shell min(K + 3, 30).

Conventions. Rotations use the pull convention of fsc.volume.rotate_volume, out(x) = vol(H x), and shifts that of
fsc.halfmap.shift_volume, out(x) = vol(x - s). A particle with pose R and shift tau sits at rot(P, R)(x - tau) in the reference
frame, so the odd half's map built with the poses (R H, H^T tau' + s), tau' = tau_odd - mean tau_odd, equals
shift_volume(rotate_volume(odd, H), s): this is how a registration is applied to the odd half's poses. Also
rotate_volume(shift_volume(mov, H s), H) = shift_volume(rotate_volume(mov, H), s).

Was: march_driver_trans.py.
"""

import numpy as np

from sfsc_refine.fsc import wedge_average as fa                  # before any tee: it reconfigures stdout on import
from sfsc_refine.fsc import halfmap as hs

SPHERES = {}        # the soft sphere of each box size, built once
N_REFINE_FIRST = 3          # refined candidates when there is no H_init (one can keep a flipped coarse candidate)


def sph(D):
    if D not in SPHERES:
        SPHERES[D] = hs.soft_sphere(D)
    return SPHERES[D]


def angle_deg(Rm):
    return float(np.degrees(np.arccos(np.clip((np.trace(Rm) - 1) / 2, -1, 1))))


def register(fm, ref, mov, K, H_prev):
    """fm.register_rotation with n_refine = N_REFINE_FIRST when H_prev is None (else 1, from H_prev); every refined candidate is
    returned with its angle from the best: (H, corr, [dict(H, corr, angle_from_best_deg)])."""
    H, corr, cands = fm.register_rotation(ref, mov, bin_factor=2, refine_bin=1, fine_shell=min(K + 3, 30),
                                          n_refine=N_REFINE_FIRST if H_prev is None else 1, H_init=H_prev, return_all=True)
    return H, corr, [dict(H=np.asarray(h).tolist(), corr=float(c), angle_from_best_deg=angle_deg(np.asarray(h).T @ H)) for h, c in cands]


def register_rigid(fm, ref, mov, K, H_prev):
    """The rotation as register(), then the shift s with shift_volume(rotate_volume(mov, H), s) ~ ref (halfmap.best_shift,
    soft sphere), then the rotation refined once from H on mov moved by H s (rotate_volume(shift_volume(mov, H s), H) =
    shift_volume(rotate_volume(mov, H), s)) and the shift refitted. Returns (H, s, corr, candidates of the first registration,
    shift corr)."""
    D = ref.shape[0]
    H, corr, cands = register(fm, ref, mov, K, H_prev)
    s, _ = hs.best_shift(ref, fm.rotate_volume(mov, H), sph(D))
    H2, corr2 = fm.register_rotation(ref, hs.shift_volume(mov, H @ s), bin_factor=2, refine_bin=1, fine_shell=min(K + 3, 30),
                                     n_refine=1, H_init=H)
    s2, sc = hs.best_shift(ref, fm.rotate_volume(mov, H2), sph(D), s0=s)
    return H2, s2, corr2, cands, sc
