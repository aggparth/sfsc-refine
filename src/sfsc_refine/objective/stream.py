#!/usr/bin/env python3
"""The SFSC objective with the particles streamed through the GPU, and its weight-volume mode.

The objective, its gradient, the Adam steps and the driver are in `objective.core` (its docstring has the formulas); this module
adds how the particles are held and the weight-volume mode, and re-exports the core's names (`run`, `Objective`, `adam_step`,
`adam_step_t`, `gauge_project`, VARIANT, ...) so that callers keep using `objective.stream`. Only the evaluation with shifts is
supported (`evaluate` asserts tau is not None).

Particle memory
  The particles stay in host RAM. `StreamRotator` makes a particle's spline coefficients when it is rotated and drops them
  afterwards (store "recompute"; store "gpu" keeps the coefficients of all particles on the GPU, as a test option). The
  coefficients of the first particles that fit in cache_gb (RunSettings; None: the setting stream_cache_gb, default 0 = none) are
  kept after their first use; this changes memory and time, not the numbers.
  `Objective.evaluate` accumulates the sums over stream batches of sbatch particles (a multiple of the sums' batch size, 5):
  each batch is rotated, masked, added to the sums and dropped. The gradient is evaluated in batches of gbatch particles, each
  rotated and masked again at the same poses. The additions happen in a fixed order, so the sums, J and the gradient do not depend
  on sbatch, gbatch or the cache. GPU memory is one particle's coefficients plus sbatch rotated particles and masks (not n of
  each), plus the gradient's working arrays for gbatch particles (the largest of these at gbatch 8, counted from the arrays),
  plus the coefficient cache.

Weight volumes (RunSettings.weight_volumes)
  W_i        RunSettings.weight_volumes: None, or per-particle weight volumes W_i (n, s, s, s) on the full centred grid (index s // 2 is zero frequency) for
             particles that are premultiplied by the contrast transfer function (RELION 5 pseudo-subtomograms). Then
             W~_i(xi) = W_i(c R_i xi) (c = RunSettings.wscale) is sampled by a cubic B-spline (so J is smooth in R; 0 outside W's grid), and a voxel
             counts for particle i when W~_i > weps x max(W_i). The sums become S_v = sum_i F_i, P = sum_i |F_i|^2 / W~_i,
             M = sum_i W~_i and N = number of counted particles; a = |S_v|^2 / M, b = (P - a) / (N - 1) on the voxels with N >= 2
             (`sums_vol`, `shells_vol`). c = s / (s + 1) maps RELION's even box s onto the odd box s + 1 used here (1.0 when
             W is given on this module's own grid). dW~/dw_k is a central difference of the interpolant in the rotation with
             step WDIFF (radians).
  Gradient: the weight derivative enters as dP = 2 Re(F_i^* dF_i) / W~_i - |F_i|^2 dW~_i / W~_i^2 and dM = dW~_i (N is
  constant), and the shifts have dP = dM = 0 (`_gradient_vol`).
"""
import math

import numpy as np

from sfsc_refine import config
from sfsc_refine.objective import core
from sfsc_refine.objective.core import (ALPHA0, ALPHA_T0, ARM, EPS, MASK_KIND, N_HALVINGS, RHO1, RHO2,  # noqa: F401
                                        SPHERE_FRAC, TRANSFORMS, VARIANT, adam_step, adam_step_t, dg_of, g_of,
                                        gauge_project, upsample2_gpu)
from sfsc_refine.objective.settings import guard

# per-particle weight volumes, their scale c and threshold: RunSettings.weight_volumes, wscale, weps (objective.settings)
WDIFF = 1e-4     # rotation step (rad) of the central difference dW~/dw_k
STORE = "recompute"           # StreamRotator store: "recompute" or "gpu"
# RunSettings.cache_gb (None: the setting stream_cache_gb): with store "recompute", the coefficients of the first particles
# that fit in cache_gb (GiB) are kept on the GPU after their first use (made once, not at every rotation); 0 = none


class StreamRotator:
    """Rotates particles on the GPU, making each particle's coefficients when needed: the particle is multiplied by the sphere,
    zero-padded in Fourier space onto a 2x grid and B-spline prefiltered (order 3, mode mirror); a rotation is sampled by
    cupyx.scipy.ndimage.affine_transform (order 3, prefilter off, mirror). Store "recompute": one particle's coefficients
    (float64) are on the GPU at a time, except those of the first m_cache particles (cache_gb), which are kept after their
    first use; store "gpu": all are kept."""

    def __init__(self, P, pre_sphere, store="recompute", cache_gb=0.0):
        import cupy as cp
        import cupyx.scipy.ndimage as ndi
        assert store in ("recompute", "gpu"), store
        self.cp, self.ndi = cp, ndi
        self.P = P
        self.n, self.D = len(P), P.shape[-1]
        self.c = (self.D - 1) / 2.0
        self.sph = cp.asarray(pre_sphere, dtype=cp.float64)
        self.store = store
        self.coef = None
        per = 8 * (2 * self.D) ** 3                       # bytes of one particle's coefficients (float64 on the 2x grid)
        self.m_cache = min(self.n, int(float(cache_gb) * 2 ** 30 // per)) if store == "recompute" else 0
        self.cache, self.have = None, None                # allocated at the first rotation (not while an older rotator is alive)
        if store == "gpu":
            self.coef = cp.empty((self.n,) + (2 * self.D,) * 3, dtype=cp.float64)
            for i in range(self.n):
                self.coef[i] = self._coef(i)
        self.njobs = 1

    def _coef(self, i):
        cp = self.cp
        v = cp.asarray(self.P[i], dtype=cp.float64) * self.sph
        out = self.ndi.spline_filter(upsample2_gpu(v), order=3, mode="mirror", output=cp.float64)
        del v
        return out

    def release(self):
        """Drop the coefficients and the cache (Objective.release_gpu); the cache is made again at the next rotation."""
        self.coef = None
        self.cache, self.have = None, None

    def _sample(self, coef, R):
        cp = self.cp
        M2 = 2.0 * np.asarray(R, dtype=np.float64)
        off = -M2.dot(np.full(3, self.c)) + 2 * self.c
        return self.ndi.affine_transform(coef, cp.asarray(M2), offset=tuple(float(x) for x in off),
                                         output_shape=(self.D,) * 3, order=3, mode="mirror", prefilter=False)

    def rotate_range(self, s0, s1, Rs):
        """Particles s0..s1-1 at poses Rs (len s1 - s0): (s1 - s0, D, D, D) float64 on the GPU."""
        cp = self.cp
        out = cp.empty((s1 - s0,) + (self.D,) * 3, dtype=cp.float64)
        if self.m_cache and self.cache is None:          # the cache, once, at the first rotation
            self.cache = cp.empty((self.m_cache,) + (2 * self.D,) * 3, dtype=cp.float64)
            self.have = np.zeros(self.m_cache, dtype=bool)
            print(f"[stream] coefficient cache (setting stream_cache_gb): {self.m_cache} of {self.n} particles, "
                  f"{self.cache.nbytes / 2 ** 30:.2f} GiB", flush=True)
        for j, i in enumerate(range(s0, s1)):
            if self.coef is not None:
                coef = self.coef[i]
            elif i < self.m_cache:                        # made at its first use, kept; the identical array _coef(i) returns
                if not self.have[i]:
                    self.cache[i] = self._coef(i)
                    self.have[i] = True
                coef = self.cache[i]
            else:
                coef = self._coef(i)
            out[j] = self._sample(coef, Rs[j])
            del coef
        return out

    def rotate_all(self, Rs):
        return self.rotate_range(0, self.n, Rs)


class Objective(core.ObjectiveCore):
    """`objective.core.ObjectiveCore` with the particles streamed: `evaluate` adds stream batches of sbatch particles to the
    sums and keeps none of them; the gradient rotates and masks each batch of gbatch particles again. With weight volumes
    (RunSettings.weight_volumes) the sums, shells and gradient are those of the weight-volume mode."""
    FP_NAME = "sfsc_stream"

    def _prepare(self):
        cg = self.settings.cache_gb
        self.cache_gb = float(config.get("stream_cache_gb")) if cg is None else float(cg)
        self.sbatch = int(self.settings.sbatch)
        assert self.sbatch % self.S.bs == 0, "sbatch must be a multiple of the sums' batch (same order of additions)"
        WV = self.settings.weight_volumes
        self.vol = WV is not None                         # per-particle weight volumes, premultiplied data
        if self.vol:
            assert len(WV) == self.n, (len(WV), self.n)
            self.wvol, self.wscale = WV, float(self.settings.wscale)
            self.weps = np.array([float(self.settings.weps) * float(np.max(w)) for w in WV])
            from scipy.spatial.transform import Rotation as _Rot
            self.wdiff = [(_Rot.from_rotvec(WDIFF * np.eye(3)[k]).as_matrix(), _Rot.from_rotvec(-WDIFF * np.eye(3)[k]).as_matrix())
                          for k in range(3)]

    def _make_rotator(self):
        return StreamRotator(self._P, self.sph, STORE, cache_gb=self.cache_gb)   # streamed: coefficients per particle (or cached)

    def fingerprint_head(self, n, v, alpha_t0, mask_kind, sphere_width):
        fp = super().fingerprint_head(n, v, alpha_t0, mask_kind, sphere_width)
        if self.vol:                                       # weight volumes
            fp += f"|wvol{len(self.wvol)}|c{self.wscale:.6f}|eps{float(self.settings.weps):g}|wd{WDIFF:g}"
        return fp

    def _wsample(self, Wcoef, R):
        """W(c R xi) on this module's grid, c = self.wscale: cubic B-spline (twice continuously differentiable, so J is smooth in
        R; trilinear interpolation gives kinks at cell faces), 0 outside W's grid (mode grid-constant). Wcoef: the spline
        coefficients of W (`wcoef`), (s, s, s) float64 on the GPU."""
        cp = self.cp
        import cupyx.scipy.ndimage as ndi
        q = self.wscale * (cp.asarray(np.asarray(R, dtype=np.float64)) @ self.W.xi) + float(Wcoef.shape[0] // 2)
        return ndi.map_coordinates(Wcoef, q, order=3, mode="grid-constant", cval=0.0, prefilter=False).reshape((self.D,) * 3)

    def wcoef(self, i):
        import cupyx.scipy.ndimage as ndi
        return ndi.spline_filter(self.cp.asarray(self.wvol[i], dtype=self.cp.float64), order=3, mode="grid-constant",
                                 output=self.cp.float64)

    def wrot(self, s0, s1, R, grad=False):
        """W~_i for particles s0..s1-1 at poses R ((b, D, D, D) float64), and with grad=True also dW~/dw_k by a central
        difference of the interpolant in the rotation, R exp(+-e e_k) ((b, 3, D, D, D))."""
        cp = self.cp
        out = cp.empty((s1 - s0,) + (self.D,) * 3, dtype=cp.float64)
        dout = cp.empty((s1 - s0, 3) + (self.D,) * 3, dtype=cp.float64) if grad else None
        for j, i in enumerate(range(s0, s1)):
            Wc = self.wcoef(i)
            out[j] = self._wsample(Wc, R[j])
            if grad:
                for k, (Ep, Em) in enumerate(self.wdiff):
                    dout[j, k] = (self._wsample(Wc, R[j] @ Ep) - self._wsample(Wc, R[j] @ Em)) / (2.0 * WDIFF)
            del Wc
        return out, dout

    def sums_vol(self, P, Wt, tau, i0, acc=None):
        """S_v = sum_i F_i, P = sum_i |F_i|^2 / W~_i (where W~_i > eps_i), M = sum_i W~_i, N = #{i: W~_i > eps_i}, accumulated
        in place over batches of the sums' size (the same order as sums_shift). i0: index of the first particle of P."""
        cp = self.cp
        S, D = self.S, self.D
        if acc is None:
            acc = dict(sum_v=cp.zeros((D, D, D), dtype=cp.complex128), prod_sum_v=cp.zeros((D, D, D), dtype=cp.float64),
                       mask_sum=cp.zeros((D, D, D), dtype=cp.float64), count=cp.zeros((D, D, D), dtype=cp.float64))
        sph = cp.asarray(self.sph)
        for s in range(0, len(P), S.bs):
            p = cp.asarray(P[s:s + S.bs], dtype=cp.float64) * sph[None]
            m = Wt[s:s + S.bs]
            v = cp.fft.fftshift(cp.fft.fftn(p, axes=(-3, -2, -1)), axes=(-3, -2, -1))
            v = v * self.phase(tau[s:s + S.bs])
            eps = cp.asarray(self.weps[i0 + s:i0 + s + len(m)])[:, None, None, None]
            ok = m > eps
            acc["sum_v"] += cp.sum(v, axis=0)
            acc["prod_sum_v"] += cp.sum(cp.where(ok, cp.abs(v) ** 2 / cp.where(ok, m, 1.0), 0.0), axis=0)
            acc["mask_sum"] += cp.sum(m, axis=0)
            acc["count"] += cp.sum(ok, axis=0)
            del p, m, v, ok
        return acc

    def shells_vol(self, res):
        """a = |S_v|^2 / M, b = (P - |S_v|^2 / M) / (N - 1) on the voxels with N >= 2; per shell A, B, eta, zeta."""
        cp = self.cp
        sv, ps, ms, nc = res["sum_v"], res["prod_sum_v"], res["mask_sum"], res["count"]
        ok = (nc >= 2) & (self.S.shell_idx >= 0)
        msd = cp.where(ok, ms, 1.0)
        a = cp.abs(sv) ** 2 / msd
        b = (ps - a) / cp.where(ok, nc - 1.0, 1.0)
        idx = self.S.shell_idx[ok]
        A, B = (np.zeros(self.S.n_shells) if idx.size == 0 else
                cp.asnumpy(cp.bincount(idx, weights=x[ok], minlength=self.S.n_shells)) for x in (a, b))
        eta = np.where(B > 0, A / np.where(B > 0, B, 1.0), 0.0)
        return dict(A=A, B=B, eta=eta, zeta=eta / (2.0 + eta), ok=ok)

    def _sums(self, R, tau):
        """The sums over stream batches of sbatch particles (each rotated, masked, added and dropped); with weight volumes the
        sums of the weight-volume mode. Nothing is kept for the gradient."""
        assert tau is not None and self.weights == "current", "sfsc_stream: only the GPU fast path (shifts, current weights)"
        res = None
        tau_ = np.asarray(tau)
        for s0 in range(0, self.n, self.sbatch):
            s1 = min(self.n, s0 + self.sbatch)
            Pb = self.rot.rotate_range(s0, s1, R[s0:s1])
            if self.vol:                                  # rotated weight volumes, premultiplied data
                Mb, _ = self.wrot(s0, s1, R[s0:s1])
                res = self.sums_vol(Pb, Mb, tau_[s0:s1], s0, acc=res)
            else:
                Mb = self.masks(R[s0:s1])
                res = self.sums_shift(Pb, Mb, tau_[s0:s1], acc=res)
            del Pb, Mb
        return res, None, None, None

    def _shells_of(self, res, P2, ok_fixed):
        return self.shells_vol(res) if self.vol else super()._shells_of(res, P2, ok_fixed)

    def gradient(self, R, state, tau=None):
        """The rotation gradient (n, 3); with tau also the shift gradient: returns (g_rot, g_tau)."""
        return self._gradient_vol(R, state, tau) if self.vol else self._gradient(R, state, tau)

    def _grad_particles(self, s0, s1, R, state):
        return self.rot.rotate_range(s0, s1, R[s0:s1])          # rotated again (not stored)

    def _grad_masks(self, s0, s1, R, state):
        return self.masks(R[s0:s1])                             # masked again (not stored)

    def _gradient_vol(self, R, state, tau=None):
        """The gradient with per-particle weight volumes (premultiplied data). Per voxel, for particle i:
        dS_v = dF_i; dP = [2 Re(F_i^* dF_i) / W~_i - |F_i|^2 dW~_i / W~_i^2] where W~_i > eps_i; dM = dW~_i; N constant;
        da = 2 Re(S_v^* dS_v) / M - |S_v|^2 dM / M^2; db = (dP - da) / (N - 1); shifts: dS_v = -2 pi i xi_a / D F_i, dP = dM = 0.
        Summed over voxels with the per-shell factors fac_s / B_s, fac_s eta_s / B_s as _gradient does."""
        cp = self.cp
        S, res = self.S, state["res"]
        sv, ms, nc = res["sum_v"], res["mask_sum"], res["count"]
        ok = (nc >= 2) & (S.shell_idx >= 0)
        msd = cp.where(ok, ms, 1.0)
        nm1 = cp.where(ok, nc - 1.0, 1.0)
        a2 = cp.abs(sv) ** 2
        wA, wB, wAt, wBt = self._voxel_weights(self.shells_vol(res), ok, tau)
        svc = cp.conj(sv)
        ik = cp.stack([cp.broadcast_to(self.ik[a], (self.D,) * 3) for a in range(3)])
        g_rot = cp.zeros((self.n, 3))
        g_t = cp.zeros((self.n, 3)) if tau is not None else None
        if not hasattr(self, "cross_cp"):
            self.cross_cp = cp.asarray(self.cross)
        for s0 in range(0, self.n, self.gbatch):
            s1 = min(self.n, s0 + self.gbatch)
            Pb = self.rot.rotate_range(s0, s1, R[s0:s1])
            dFall, F = self._transforms(Pb, ik)
            del Pb
            if tau is not None:
                ph = self.phase(tau[s0:s1])
                F = F * ph
                dFall = dFall * ph[:, None]
                del ph
            w, dw = self.wrot(s0, s1, R[s0:s1], grad=True)
            oki = w > cp.asarray(self.weps[s0:s1])[:, None, None, None]
            wsafe = cp.where(oki, w, 1.0)
            F2 = cp.abs(F) ** 2
            dP = cp.where(oki[:, None], 2 * cp.real(cp.conj(F)[:, None] * dFall) / wsafe[:, None] - (F2 / wsafe ** 2)[:, None] * dw, 0.0)
            d_a2 = 2 * cp.real(svc * dFall)
            del dFall
            dA = d_a2 / msd - a2 * dw / msd ** 2
            dB = (dP - dA) / nm1
            del d_a2, dP, dw
            g_rot[s0:s1] = (wA * dA - wB * dB).sum(axis=(2, 3, 4))
            del dA, dB
            if tau is not None:
                im = cp.imag(svc * F)
                for a in range(3):
                    dA_t = (4 * math.pi / self.D) * self.xi[a] * im / msd
                    dB_t = -dA_t / nm1
                    g_t[s0:s1, a] = (wAt * dA_t - wBt * dB_t).sum(axis=(1, 2, 3))
                del im
            del F, w, oki, wsafe, F2
        return cp.asnumpy(g_rot) if tau is None else (cp.asnumpy(g_rot), cp.asnumpy(g_t))


def run(P, mask, R_start, outdir, **kw):
    """`objective.core.run` with this module's Objective (particles streamed); the same arguments and results."""
    return core.run(Objective, P, mask, R_start, outdir, **kw)


guard(__import__("sys").modules[__name__])   # the old module settings raise (objective.settings.MOVED)
