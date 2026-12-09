#!/usr/bin/env python3
"""Particle rotation with a selectable interpolation method (CPU, scipy), used by the reference and fast objectives.

Order-1 interpolation attenuates high frequencies by an amount that depends on each voxel's sub-voxel offset, so two poses that
differ only by a common rotation are blurred differently. The arms below are intended to reduce that pose-dependent blur by
rotating in a more nearly band-limited way.

Arms (all rotate about c = (D-1)/2 with output(o) = input(R (o - c) + c), the geometry.rotation.rotateTomominer geometry):

  o1      scipy affine_transform, order 1
  o3      order 3 B-spline
  o5      order 5 B-spline
  os2o3   the volume is first sinc-interpolated onto a 2x grid by Fourier zero-padding (exact for a band-limited volume), then
          sampled with an order-3 B-spline. The closest to band-limited rotation that is affordable; an FFT-shear rotation was
          considered and rejected because its shears alias frequencies inside the shells SFSC uses unless each is split into
          sub-steps of <~8 deg, which costs ~30 s per evaluation.

`Rotator(P, arm, pre_sphere, njobs)` precomputes per particle whatever the arm needs (spline coefficients, the 2x grid) so that a
rotation is only the sampling step; `rotate_masks` rotates the shared wedge mask by every pose.

`pre_sphere`: multiply the particle by the soft sphere BEFORE rotating. In the continuum S.(v o R) = (S.v) o R, since S is
rotation-invariant about c, so this changes nothing in principle; in practice it removes the box-edge discontinuity that would
otherwise ring through the Fourier oversampling. When used, it is applied to every arm, so the arms differ only in interpolation.

The wedge mask is rotated as in objective.shell_sfsc.rotate_mask (order 1, min-max normalise, threshold 0.5) in every arm: it is
binary, and holding its handling fixed isolates the particle interpolation.

Was: interp_rotation.py.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.ndimage as SN

from sfsc_refine.objective import shell_sfsc as oc

ARMS = ("o1", "o3", "o5", "os2o3")
_SPLINE_MODE = "mirror"     # content is ~0 at the box faces once pre-sphered


def upsample2(v):
    """Fourier zero-padding onto a 2x grid; sample j lands on index 2j."""
    N = v.shape[0]
    M = 2 * N
    F = np.fft.fftshift(np.fft.fftn(v))
    G = np.zeros((M, M, M), dtype=np.complex128)
    a = M // 2 - N // 2
    G[a:a + N, a:a + N, a:a + N] = F
    return np.real(np.fft.ifftn(np.fft.ifftshift(G))) * (M / N) ** 3


class Rotator:
    """Precomputes, per particle, whatever the arm needs (spline coefficients,
    the 2x grid), so a rotation is only the sampling step."""

    def __init__(self, P, arm, pre_sphere=None, njobs=32):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.D = P.shape[-1]
        self.njobs = oc.pool_size(njobs)                  # SFSC_NJOBS when set (shell_sfsc.pool_size)
        self.pre = pre_sphere
        self.c = (self.D - 1) / 2.0
        if pre_sphere is not None:
            src = [np.asarray(p, dtype=np.float64) * pre_sphere for p in P]
        elif arm == "o1":
            # Keep the input dtype (float32 particles), exactly as
            # shell_sfsc.rotate_volume does, so this arm reproduces its numbers bit for bit.
            src = [np.asarray(p) for p in P]
        else:
            src = [np.asarray(p, dtype=np.float64) for p in P]
        self.coef = self._prepare(src)

    def _prepare(self, src):
        def one(p):
            if self.arm == "o1":
                return p
            if self.arm in ("o3", "o5"):
                return SN.spline_filter(p, order=int(self.arm[1]), mode=_SPLINE_MODE,
                                        output=np.float64)
            return SN.spline_filter(upsample2(p), order=3, mode=_SPLINE_MODE,
                                    output=np.float64)
        with ThreadPoolExecutor(max_workers=self.njobs) as ex:
            return list(ex.map(one, src))

    def prepare_fields(self, fields):
        """Same preparation for arbitrary per-particle fields (gradients)."""
        return self._prepare(fields)

    def sample(self, coef, R):
        c = self.c
        shape = (self.D,) * 3
        if self.arm == "o1":
            return SN.affine_transform(coef, R, offset=-R.dot(np.full(3, c)) + c,
                                       output_shape=shape, order=1, mode="constant",
                                       cval=0.0, prefilter=True)
        if self.arm in ("o3", "o5"):
            return SN.affine_transform(coef, R, offset=-R.dot(np.full(3, c)) + c,
                                       output_shape=shape, order=int(self.arm[1]),
                                       mode=_SPLINE_MODE, prefilter=False)
        M2 = 2.0 * R
        return SN.affine_transform(coef, M2, offset=-M2.dot(np.full(3, c)) + 2 * c,
                                   output_shape=shape, order=3, mode=_SPLINE_MODE,
                                   prefilter=False)

    def rotate(self, i, R):
        return self.sample(self.coef[i], R)

    def rotate_all(self, Rs, idx=None):
        idx = list(range(len(self.coef))) if idx is None else list(idx)
        out = np.empty((len(idx),) + (self.D,) * 3, dtype=np.float64)

        def one(j):
            out[j] = self.rotate(idx[j], Rs[j])
        with ThreadPoolExecutor(max_workers=self.njobs) as ex:
            list(ex.map(one, range(len(idx))))
        return out


def rotate_masks(mask, Rs, njobs=32):
    """The mask rotated by every pose in Rs (shell_sfsc.rotate_mask), as an int8 array of shape (len(Rs),) + mask.shape."""
    njobs = oc.pool_size(njobs)
    out = np.empty((len(Rs),) + mask.shape, dtype=np.int8)

    def one(i):
        out[i] = oc.rotate_mask(mask, Rs[i])
    with ThreadPoolExecutor(max_workers=njobs) as ex:
        list(ex.map(one, range(len(Rs))))
    return out


def self_test():
    """o1 without pre-sphere must equal shell_sfsc.rotate_volume exactly; the higher
    arms are compared with the analytic rotation of a smooth test volume."""
    import time
    spec, P, mask, _ = oc.load("10deg", 4)
    rng = np.random.default_rng(99)
    Rs, _ = oc.random_rotations(rng, 4, 17.0)
    ref = np.array([oc.rotate_volume(P[i], Rs[i], "constant") for i in range(4)])
    o1 = Rotator(P, "o1").rotate_all(Rs)
    assert np.array_equal(ref.astype(np.float64), o1), "o1 differs from the Check 1-3 path"
    print("o1 (no pre-sphere) is bit-identical to objective_checks.rotate_volume")
    # Smooth band-limited test volume: a Gaussian blob, rotated analytically.
    D = P.shape[-1]
    g = np.arange(D) - (D - 1) / 2
    zz, yy, xx = np.meshgrid(g, g, g, indexing="ij")
    X = np.stack([zz, yy, xx])
    mu = np.array([6.0, -4.0, 9.0])
    blob = lambda Y: np.exp(-((Y[0] - mu[0]) ** 2 + 0.5 * (Y[1] - mu[1]) ** 2
                              + 2 * (Y[2] - mu[2]) ** 2) / (2 * 2.5 ** 2))
    v = blob(X)
    R = Rs[0]
    truth = blob(np.einsum("ij,jklm->iklm", R, X))
    for arm in ARMS:
        t0 = time.time()
        rot = Rotator(v[None], arm)
        t1 = time.time()
        out = rot.rotate(0, R)
        t2 = time.time()
        err = np.abs(out - truth).max() / truth.max()
        print(f"{arm:<6} max rel error on a smooth blob {err:.2e}  "
              f"(prepare {t1 - t0:.2f}s, sample {t2 - t1:.2f}s)")


if __name__ == "__main__":
    self_test()
