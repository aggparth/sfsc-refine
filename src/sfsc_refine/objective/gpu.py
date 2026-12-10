#!/usr/bin/env python3
"""The SFSC objective with every particle held on the GPU.

The objective, its gradient, the Adam steps and the driver are in `objective.core` (its docstring has the formulas); this module
adds how the particles are held, and re-exports the core's names (`run`, `Objective`, `adam_step`, `adam_step_t`,
`gauge_project`, VARIANT, ...) so that callers keep using `objective.gpu`.

Particle memory
  Everything is kept on the GPU (float64; the wedge weights float32): `GpuRotator` prepares every particle's spline coefficients
  once and keeps them ((2D)^3 x 8 bytes per particle), and the rotated particles and the wedge weights of all n particles stay
  on the GPU between the evaluation and the gradient. The gradient is evaluated in batches of gbatch particles (RunSettings)
  and stays on the GPU until one copy at the end. `Objective.release_gpu` and `rebuild_gpu` free and rebuild the coefficients,
  so that two objectives can take turns on one GPU. `shift_volumes_gpu` shifts a set of volumes circularly by whole or
  fractional voxels on the GPU (host arrays in and out). `objective.stream` streams the particles through the GPU instead; its
  numbers are the same.
"""
import numpy as np

from sfsc_refine.objective import core
from sfsc_refine.objective.core import (ALPHA0, ALPHA_T0, ARM, EPS, MASK_KIND, N_HALVINGS, RHO1, RHO2,  # noqa: F401
                                        SPHERE_FRAC, TRANSFORMS, VARIANT, adam_step, adam_step_t, dg_of, g_of,
                                        gauge_project, upsample2_gpu)
from sfsc_refine.objective.settings import guard


class GpuRotator:
    """Rotates particles on the GPU: a particle is multiplied by the sphere, zero-padded in Fourier space onto a 2x grid and
    B-spline prefiltered (order 3, mode mirror); the coefficients are prepared once and kept on the GPU in float64. A rotation
    is sampled by cupyx.scipy.ndimage.affine_transform (order 3, prefilter off, mirror). Same arithmetic as
    `geometry.interp_rotation.Rotator` (arm os2o3), which uses scipy on a CPU thread pool."""

    def __init__(self, P, pre_sphere):
        import cupy as cp
        import cupyx.scipy.ndimage as ndi
        self.cp, self.ndi = cp, ndi
        self.n, self.D = len(P), P.shape[-1]
        D = self.D
        self.c = (D - 1) / 2.0
        sph = cp.asarray(pre_sphere, dtype=cp.float64)
        self.coef = cp.empty((self.n, 2 * D, 2 * D, 2 * D), dtype=cp.float64)
        for i in range(self.n):
            v = cp.asarray(P[i], dtype=cp.float64) * sph
            self.coef[i] = ndi.spline_filter(upsample2_gpu(v), order=3, mode="mirror", output=cp.float64)
            del v
        self.njobs = 1                                   # no CPU pool (attribute kept for callers that read it)

    def release(self):
        """Drop the coefficients (Objective.release_gpu)."""
        self.coef = None

    def sample(self, i, R):
        cp = self.cp
        M2 = 2.0 * np.asarray(R, dtype=np.float64)
        off = -M2.dot(np.full(3, self.c)) + 2 * self.c
        return self.ndi.affine_transform(self.coef[i], cp.asarray(M2), offset=tuple(float(x) for x in off),
                                         output_shape=(self.D,) * 3, order=3, mode="mirror", prefilter=False)

    def rotate_all(self, Rs):
        cp = self.cp
        out = cp.empty((self.n,) + (self.D,) * 3, dtype=cp.float64)
        for i in range(self.n):
            out[i] = self.sample(i, Rs[i])
        return out


def shift_volumes_gpu(P, d, batch=16):
    """`optimise.trans_align.shift_volumes` on the GPU: f_i(x - d_i) circularly via exp(-2 pi i k . d_i / D); host array in,
    host array out."""
    import cupy as cp
    P = np.asarray(P, dtype=np.float64)
    D = P.shape[-1]
    k = cp.fft.fftfreq(D) * D
    K = cp.stack(cp.meshgrid(k, k, k, indexing="ij"))
    out = np.empty_like(P)
    d = np.asarray(d, dtype=np.float64)
    for s in range(0, len(P), batch):
        p = cp.asarray(P[s:s + batch])
        ph = cp.exp((-2j * np.pi / D) * cp.einsum("ba,axyz->bxyz", cp.asarray(d[s:s + batch]), K))
        out[s:s + batch] = cp.asnumpy(cp.real(cp.fft.ifftn(cp.fft.fftn(p, axes=(1, 2, 3)) * ph, axes=(1, 2, 3))))
        del p, ph
    return out


class Objective(core.ObjectiveCore):
    """`objective.core.ObjectiveCore` with every particle's coefficients on the GPU; `evaluate` keeps the rotated particles and
    masks of all n particles in its state, and the gradient reads them from there."""
    FP_NAME = "sfsc_gpu"

    def _make_rotator(self):
        return GpuRotator(self._P, self.sph)            # coefficients and rotations on the GPU

    def _sums(self, R, tau):
        Prot = self.rot.rotate_all(R)
        M = self.masks(R)
        res = self.S.sums(Prot, M, self.sph, weighted=self.weighted) if tau is None else self.sums_shift(Prot, M, tau)
        P2 = None if self.weights == "current" else self.sum_sq(M)
        return res, Prot, M, P2

    def _grad_particles(self, s0, s1, R, state):
        return state["P"][s0:s1]                        # as evaluate rotated them

    def _grad_masks(self, s0, s1, R, state):
        return state["M"][s0:s1]


def run(P, mask, R_start, outdir, **kw):
    """`objective.core.run` with this module's Objective (every particle on the GPU); the same arguments and results."""
    return core.run(Objective, P, mask, R_start, outdir, **kw)


guard(__import__("sys").modules[__name__])   # the old module settings raise (objective.settings.MOVED)
