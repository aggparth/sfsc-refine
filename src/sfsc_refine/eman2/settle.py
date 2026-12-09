#!/usr/bin/env python3
"""Rotation-residual statistics for comparing two sets of per-particle poses.

Poses are rotation matrices of shape (N, 3, 3). Because a set of poses is only defined up to a common global rotation (the gauge),
the disagreement between two pose sets is measured after removing their mean relative rotation.

  mean_rotation(C)    the rotation nearest (in the Frobenius norm, via singular value decomposition) to the mean of the
                      matrices C (N, 3, 3), with determinant +1
  deviation_deg(C, G) angle in degrees of each C_i relative to a rotation G: arccos((trace(C_i G^T) - 1) / 2)
  deviations(Ra, Rb)  angle of each Ra_i^T Rb_i from the mean of those products; invariant to a global rotation applied to
                      either pose set

Was: compare_10deg_eman2.py.
"""

import numpy as np

from sfsc_refine.fsc import wedge_average as fa                  # before any output redirection: it reconfigures stdout on import


def mean_rotation(C):
    U, _, Vt = np.linalg.svd(C.mean(axis=0))
    G = U @ Vt
    if np.linalg.det(G) < 0:
        U[:, -1] *= -1
        G = U @ Vt
    return G


def deviation_deg(C, G):
    rel = np.einsum('nij,kj->nik', C, G)
    tr = np.trace(rel, axis1=1, axis2=2)
    return np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))


def deviations(Ra, Rb):
    """Angle of each Ra_i^T Rb_i from their mean rotation (deg): gauge-invariant per-particle disagreement."""
    C = np.swapaxes(Ra, 1, 2) @ Rb
    return deviation_deg(C, mean_rotation(C))
