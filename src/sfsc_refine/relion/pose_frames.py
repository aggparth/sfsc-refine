#!/usr/bin/env python3
"""Comparing the final rotations of runs on nested particle subsets, one global frame rotation removed.

Runs on different particle sets may store their poses in frames that differ by one rotation of the map. `frame` estimates that
rotation robustly between two runs' rotations of the same particles, and `angle` gives the per-particle angular distance
(degrees) once it is removed.

Conventions: rotations are (n, 3, 3) arrays; `so3` projects a matrix to the nearest rotation (singular value decomposition with
the determinant fixed to +1).

Was: tools/nested_pose_check.py.
"""

import numpy as np


def angle(A, B):
    """Angle (deg) between rotations A[i] and B[i]."""
    c = (np.einsum("nij,nij->n", A, B) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def so3(M):
    U, _, Vt = np.linalg.svd(M)
    return U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def frame(Rs, Rb):
    """One global rotation H between two runs' frames, robustly (chordal mean, then refits on the particles within 60, 30, 15 deg).
    right: Rs_i ~ Rb_i H (X_i = Rb_i^T Rs_i); left: Rs_i ~ H Rb_i (X_i = Rs_i Rb_i^T). Returns (side, H, per-particle angles)."""
    best = None
    for side in ("right", "left"):
        X = np.einsum("nji,njk->nik", Rb, Rs) if side == "right" else np.einsum("nij,nkj->nik", Rs, Rb)
        H = so3(X.sum(0))
        for cut in (60.0, 30.0, 15.0):
            keep = angle(np.broadcast_to(H, X.shape), X) < cut
            if keep.sum() >= 10:
                H = so3(X[keep].sum(0))
        th = angle(np.broadcast_to(H, X.shape), X)
        if best is None or np.median(th) < np.median(best[2]):
            best = (side, H, th)
    return best
