#!/usr/bin/env python3
"""Wedge masks for a rotated particle, three ways.

The shared mask 1000_Masks/00.mrc in the source data folder (setting "source_data") is exactly

    W(xi) = [ atan2(|xi_0|, |xi_2|) <= 60 deg ]  and  [ |xi| <= 45.5 ]

in fftshifted, centred index coordinates (tilt axis = array axis 1): the analytic W reproduces the file with zero mismatched
voxels (`self_test` re-checks it). A particle rotated by R (pull convention, output(o) = input(R o)) has Fourier transform
F(R xi), so its mask is W(R xi).

  cur   the default: rotate the mask volume with order-1 interpolation, min-max normalise, threshold at 0.5
        (interp_rotation.rotate_masks / shell_sfsc.rotate_mask)
  ana   W(R xi) evaluated exactly at every grid frequency: binary, but with no interpolation, so no voxel flips except where R
        really moves it across the wedge boundary
  soft  the same boundary with a raised-cosine angular edge: weight 1 at arc distance <= -h voxels inside the boundary, 0 at
        >= +h outside, 0.5 on it. Continuous in R, so the objective is differentiable in the mask as well as in the particle.
        Used as weights in SFSC: Mhat = sum w_i, mu = sum w_i F_i / Mhat,
        var = (sum w_i |F_i|^2 - Mhat |mu|^2) / (Mhat - 1).
        For w in {0, 1} this is exactly the binary SFSC. (With fractional weights the (Mhat - 1) denominator is not the exact
        unbiased correction; it is kept so that the formula is the one used everywhere else.)

`WedgeMasks(D, soft_halfwidth)` computes the 'ana' and 'soft' masks on the GPU (`weights` for one pose, `for_poses` for many,
which also serves 'cur' from the file mask); half_angle (RunSettings.half_angle, default DEFAULT_HALF_ANGLE_DEG) and R_MAX are the
wedge half-angle and the radius limit above.
"""
import math
import os

import numpy as np
from sfsc_refine import config
from sfsc_refine.objective.settings import guard


DEFAULT_HALF_ANGLE_DEG = 60.0     # the ribosome data; a data set's manifest may give another (RunSettings.half_angle)
R_MAX = 45.5


class WedgeMasks:
    def __init__(self, D, soft_halfwidth=1.0, half_angle=None):
        import cupy as cp
        self.cp = cp
        self.D = D
        c = D // 2
        g = cp.arange(D, dtype=cp.float64) - c
        Z, Y, X = cp.meshgrid(g, g, g, indexing="ij")
        self.xi = cp.stack([Z.ravel(), Y.ravel(), X.ravel()])
        self.h = soft_halfwidth
        self.half_angle = DEFAULT_HALF_ANGLE_DEG if half_angle is None else float(half_angle)

    def weights(self, R, kind):
        """Mask for one pose R: int8 {0,1} for 'ana', float32 [0,1] for 'soft'."""
        cp = self.cp
        q = cp.asarray(R) @ self.xi                    # R xi
        rad = cp.sqrt((q * q).sum(0))
        a0, a2 = cp.abs(q[0]), cp.abs(q[2])
        ang = cp.arctan2(a0, a2)                       # 0 on the xi_2 axis
        th = math.radians(self.half_angle)
        inside_r = rad <= R_MAX
        if kind == "ana":
            w = (ang <= th + 1e-12) & inside_r
            return cp.asnumpy(w.reshape((self.D,) * 3)).astype(np.int8)
        if kind == "soft":
            # arc distance to the boundary, measured in the (xi_0, xi_2) plane
            rho = cp.sqrt(a0 * a0 + a2 * a2)
            d = rho * (ang - th)
            t = cp.clip((d + self.h) / (2 * self.h), 0, 1)
            w = (0.5 + 0.5 * cp.cos(math.pi * t)) * inside_r
            return cp.asnumpy(w.reshape((self.D,) * 3)).astype(np.float32)
        raise ValueError(kind)

    def for_poses(self, Rs, kind, file_mask=None):
        if kind == "cur":
            from sfsc_refine.geometry import interp_rotation as ir
            return ir.rotate_masks(file_mask, Rs)
        dt = np.int8 if kind == "ana" else np.float32
        out = np.empty((len(Rs),) + (self.D,) * 3, dtype=dt)
        for i, R in enumerate(Rs):
            out[i] = self.weights(R, kind)
        return out


def self_test():
    from sfsc_refine.io.mrc import READ_mrc
    m = READ_mrc(os.path.join(config.get("source_data"), "1000_Masks", "00.mrc")) >= 0.5
    W = WedgeMasks(m.shape[0])
    a = W.weights(np.eye(3), "ana").astype(bool)
    s = W.weights(np.eye(3), "soft")
    print(f"analytic wedge vs 00.mrc at identity: {int((a != m).sum())} mismatched voxels "
          f"of {m.size}")
    print(f"soft wedge: {(s >= 0.5).sum()} voxels >= 0.5 vs {m.sum()} in the file; "
          f"{int(((s > 0) & (s < 1)).sum())} fractional")
    assert (a != m).sum() == 0


guard(__import__("sys").modules[__name__])   # the old module settings raise (objective.settings.MOVED)


if __name__ == "__main__":
    self_test()
