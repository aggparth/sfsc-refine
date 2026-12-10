#!/usr/bin/env python3
"""The SFSC objective, its analytic gradient and the optimiser, shared by the two ways of holding the particles.

`objective.gpu` (every particle's spline coefficients and the rotated particles kept on the GPU) and `objective.stream` (the
particles in host RAM, streamed through the GPU in batches; per-particle weight volumes) each define an `Objective` on top of
`ObjectiveCore` here and a `run` that calls `run` here with it. Everything below is the same arithmetic for both; the two
modules give the same numbers (tests/gpu/test_gpu_objective.py, test_stream_matches_gpu). Until 11 Dec 2026 each module carried
its own copy of this code (phase 3 step 2 of the package plan).

Maximises J = sum_r g(eta_r) over the shells r 1..K (RunSettings.shells, `objective.settings`, set for each pass by
optimise.passes.run_pass; shell 0, the DC voxel, is excluded) with respect to a rotation R_i and a shift tau_i per particle, by
gradient ascent with Adam (adaptive moment estimation) on SO(3) x R^3. Here eta_r is the per-shell signal-to-noise ratio of
`objective.shell_sfsc` and zeta_r = eta_r / (2 + eta_r) the Fourier shell correlation (FSC) it implies, the shell-wise SFSC;
g(eta) = zeta by default.

Objective (per Fourier voxel xi, with the sphered particle u_i rotated by R_i, F_i its transform, w_i the wedge weight)
  rotation   the particle is multiplied by a soft sphere (raised-cosine edge starting at SPHERE_FRAC of D/2), zero-padded in
             Fourier space onto a 2x grid, B-spline prefiltered (order 3, mode mirror) and sampled by affine_transform (order 3,
             prefilter off, mirror); the coefficients are float64, (2D)^3 x 8 bytes per particle. The sphere is applied again to
             the rotated particle before the FFT.
  masks      soft wedge weights from `geometry.wedge_masks` (MASK_KIND "soft", the half angle from RunSettings.half_angle),
             float32, computed on the GPU at every pose.
  shifts     tau_i (voxels, reference-frame array axes) enters as the phase ramp phi_i(xi) = exp(-2 pi i xi . tau_i / D) on the
             transform of the rotated, sphered particle; xi are the fftshifted integer coordinates, D the box size. With
             tau None (VARIANT translation False) there are no shifts (objective.gpu only).
  sums       S_v = sum_i w_i F_i, P = sum_i w_i |F_i|^2, M = sum_i w_i (per voxel; `sums_shift`, accumulated in float64).
  per shell  on the voxels with M >= 2: A_r = sum |S_v|^2 / M, B_r = sum (P - |S_v|^2 / M) / (M - 1), eta_r = A_r / B_r,
             zeta_r = eta_r / (2 + eta_r) (the formulas of `objective.shell_sfsc`, with the weights w_i in place of 0/1 masks).
  transform  VARIANT["transform"] selects the function g of eta_r that is summed: "sfsc" eta / (2 + eta) | "linear" eta |
             "log" log(1 + eta). The gradient's shell factor is g'(eta): 2 / (2 + eta)^2 | 1 | 1 / (1 + eta).
  Supported: soft masks, weights "current", gate "hard", grad_fields "rotated"; the constructor asserts them. `shells` still
  accepts the weights "noise" / "both" and the smooth gate, which no run can reach. Removed on 11 Dec 2026 (never reachable since
  the package was made: the constructors asserted them off): point-group symmetry, soft poses, the per-particle noise term,
  grad_fields "stored" and per-shell weights (SHELL_W).

Gradient (rotation), with respect to right perturbations R_i -> R_i exp(w), w in R^3 (grad_fields "rotated")
  d F_i / d w_k = FFT(S . grad v . (e_k x o)), where v(o) = u_i(R_i o) is the rotated particle and S the sphere: with
  d v / d w_k = sum_j (d_j u)(R o) [R (e_k x o)]_j = grad v(o) . (e_k x o), because (d_j u)(R o) = sum_a R_ja d_a v(o) and
  R^T R = I. grad v is a spectral derivative on the GPU; nothing is stored. It is the derivative of the band-limited rotated
  volume, not of the spline interpolant. With dA = d(|S_v|^2 / M) and dB = d((P - |S_v|^2 / M) / (M - 1)) per voxel,
  d zeta_r = 2 / (2 + eta_r)^2 (dA_r - eta_r dB_r) / B_r, differentiated in full. The derivative of the soft mask weights is
  included. The sum over voxels uses per-voxel weights fac_s / B_s and fac_s eta_s / B_s of the voxel's shell s (fac = g'(eta)),
  which equals summing per shell first, in a different order. The gradient for the shifts needs no further FFT:
  d F_i / d tau_a = -2 pi i xi_a / D F_i.
  Gauge: a common right rotation of all particles leaves SFSC unchanged, so the rotation gradients sum to zero and the mean is
  removed (`gauge_project`); likewise a common shift is removed from the shift gradient.

Update (`run`)
  Adam moments with rho1 = 0.91, rho2 = 0.95, eps = 1e-8; R <- R exp(step) with the first moment parallel-transported by
  exp(+-prev / 2) (`optimise.transport.so3_parallel_transport`); the first step size is ALPHA0 = 0.87 / 25. The shifts have a
  second Adam on R^3 per particle with first step ALPHA_T0 = 0.5 voxels and no transport. One trial changes rotations and shifts
  together; it is accepted only if J (minus the penalty, below) exceeds the best so far, otherwise both step sizes are halved.
  The run stops when the step has been halved N_HALVINGS = 11 times, after maxRejectStreak consecutive
  rejections, or after maxIter accepted steps. After an accepted step the step size returns to its start value and the halving
  count to 0 (step_rule "reset"), or the step size doubles up to its start value and the count falls by one ("grow").
  VARIANT switches (override with run(variant=...), every key must be present):
    transport      "coded" transports by exp(+prev / 2) | "fixed" by exp(-prev / 2)
    project_step   False | True: subtract the mean step over particles after Adam
    second_moment  "component" one per body axis | "scalar" one per particle, |g|^2 / 3
    transform, step_rule   as above
    stop_rel       None | a number: stop when the last 10 accepted steps raised J by less than stop_rel x |J| in all
    gate, weights, grad_fields   gate "hard" (voxels with M >= 2), weights "current" and grad_fields "rotated" are what is
                   supported; `Objective` asserts them. The keys stay in VARIANT because the checkpoint fingerprint lists them.
    translation    False | True: a shift tau_i per particle (run(..., tau_start=..., return_tau=True) gives the start and returns
                   the shifts as a fifth value).
  prior      None, or dict(s_r_deg, s_t_vox, lam, R_anchor, tau_anchor): the run maximises J - P with
             P = (lam / 2n) sum_i (|log(R_a,i^T R_i)|^2 / s_r^2 + |tau_i - tau_a,i|^2 / s_t^2) (rotation angle in radians);
             gradients -(lam / n) theta_i / s_r^2 and -(lam / n)(tau_i - tau_a,i) / s_t^2 with theta_i = log(R_a,i^T R_i).
  shift_ctl  None, or dict with any of shells (the shift gradient over shells 1..shells only, or "half": shells 1..K // 2 of the
             current K; rotations and J keep shells 1..K), freeze_after (no shift step after that many accepted steps) and rmax
             (every trial |tau_i - tau_start,i| is projected onto a ball of rmax voxels).
  k_update   None or a `k_selection.kratchet.KRatchet` (Dynamic K): at every due accepted step and at every stop it measures K
             at the current poses with RELION and may raise K (Objective.set_shells); the poses are then re-scored and that J
             becomes the acceptance baseline (a rise at a stop cancels the stop).
  ckpt       a checkpoint file (`optimise.checkpoint`); every ckpt_every accepted steps the poses, shifts, both Adams' moments,
             step sizes, counters and J histories are saved, and a run started with an existing checkpoint of the same
             fingerprint (particles, shells, switches) continues from it, recomputing the gradient at the saved poses.
  Each accepted step writes algorithm_logs.json in outdir with J, the poses, the mean step, and the diagnostics: the gauge share
  of the raw gradient |sum g| / sum |g|, the common part of the step before and after projection, and J over shells 1-K and
  over the shells above K (J_above_K) separately.

What `objective.gpu` and `objective.stream` provide (the hooks of ObjectiveCore)
  FP_NAME                 the name that starts the checkpoint fingerprint ("sfsc_gpu", "sfsc_stream")
  _prepare()              host-side setup before the rotator is made (stream: batch size, cache size, weight volumes)
  _make_rotator()         the particle rotator (GpuRotator, StreamRotator); also `rebuild_gpu`
  _sums(R, tau)           the sums at poses R: (res, rotated particles or None, masks or None, P2 or None)
  _grad_particles(s0, s1, R, state), _grad_masks(...)   one gradient batch's rotated particles and masks
  optionally _shells_of, gradient and fingerprint_head (stream: weight-volume mode)
"""
import json
import math
import os
import time

import numpy as np

from sfsc_refine.objective import shell_sfsc as oc
from sfsc_refine.geometry import wedge_masks as mm
from sfsc_refine.objective.settings import RunSettings

ARM = "os2o3"
MASK_KIND = "soft"            # wedge weights in [0, 1] (geometry.wedge_masks)
SPHERE_FRAC = 0.9
ALPHA0 = 0.87 / 25
N_HALVINGS = 11
RHO1, RHO2, EPS = 0.91, 0.95, 1e-8
# grad_fields "rotated" since 11 Dec 2026 (before: "stored", which the objectives refused, so every caller passed "rotated")
VARIANT = dict(transport="coded", project_step=False, gate="hard", second_moment="component", weights="current",
               translation=False, grad_fields="rotated", transform="sfsc", step_rule="reset", stop_rel=None)
TRANSFORMS = ("sfsc", "linear", "log")
ALPHA_T0 = 0.5                # voxels: the first shift step (a heuristic)


def upsample2_gpu(v):
    """`geometry.interp_rotation.upsample2` on the GPU: Fourier zero-padding onto a 2x grid; sample j lands on index 2j
    (cupy in, cupy out)."""
    import cupy as cp
    N = v.shape[0]
    M = 2 * N
    F = cp.fft.fftshift(cp.fft.fftn(v))
    G = cp.zeros((M, M, M), dtype=cp.complex128)
    a = M // 2 - N // 2
    G[a:a + N, a:a + N, a:a + N] = F
    return cp.real(cp.fft.ifftn(cp.fft.ifftshift(G))) * (M / N) ** 3


def g_of(eta, transform):
    """g(eta) per shell."""
    if transform == "sfsc":
        return eta / (2.0 + eta)
    return eta if transform == "linear" else np.log1p(eta)


def dg_of(eta, transform):
    """g'(eta) per shell."""
    if transform == "sfsc":
        return 2.0 / (2.0 + eta) ** 2
    return np.ones_like(eta) if transform == "linear" else 1.0 / (1.0 + eta)


class ObjectiveCore:
    """J and its gradient for one set of particles (module docstring); `objective.gpu.Objective` and
    `objective.stream.Objective` add how the particles are held."""
    FP_NAME = None

    def __init__(self, P, mask, mask_kind=MASK_KIND, weights=None, gate=None, grad_fields=None, transform=None,
                 sphere_width=None, settings=None):
        import cupy as cp
        self.cp = cp
        self.n, self.D = len(P), P.shape[-1]
        D = self.D
        self.S = oc.ShellSFSC(D)
        self.settings = RunSettings() if settings is None else settings   # objective.settings
        self.shell_range = tuple(self.settings.shells)  # shells lo..hi-1 (1..K); a rise of K inside a pass: set_shells
        self.half_angle = float(self.settings.half_angle)
        self.W = mm.WedgeMasks(D, half_angle=self.half_angle)
        self.kind = mask_kind
        self.weighted = mask_kind == "soft"
        self.weights = VARIANT["weights"] if weights is None else weights
        self.gate = VARIANT["gate"] if gate is None else gate
        self.grad_fields = VARIANT["grad_fields"] if grad_fields is None else grad_fields
        self.transform = VARIANT["transform"] if transform is None else transform
        assert self.weights in ("current", "noise", "both") and self.gate in ("hard", "smooth")
        assert self.transform in TRANSFORMS
        # With 0/1 weights M is an integer and the smooth gate would drop the M = 2 voxels; the "noise" and "both" weights equal
        # the "current" formula for 0/1 weights. Both options are for the soft mask only.
        assert self.weighted or (self.weights == "current" and self.gate == "hard")
        self.default = self.weights == "current" and self.gate == "hard"
        self.file_mask = mask
        # sphere_width: the raised-cosine edge in voxels (None: 4, the default of shell_sfsc.soft_sphere). A Fourier-cropped box
        # D' passes 4 D'/D, which is the same physical sphere.
        self.sph = oc.soft_sphere(D, SPHERE_FRAC) if sphere_width is None else oc.soft_sphere(D, SPHERE_FRAC, width_vox=float(sphere_width))
        self.sph_cp = cp.asarray(self.sph)
        assert ARM == "os2o3" and self.grad_fields == "rotated" and self.default and self.weighted, \
            f"{self.FP_NAME}: only the fast path (os2o3, grad_fields rotated, soft masks, current weights, hard gate)"
        self._P = P                                     # kept on the host to make the rotator again (rebuild_gpu)
        self.gbatch = int(self.settings.gbatch)
        self._prepare()
        self.rot = self._make_rotator()
        c = (D - 1) / 2.0
        g = np.arange(D) - c
        X = np.stack(np.meshgrid(g, g, g, indexing="ij"))
        self.cross = np.zeros((3, 3) + X.shape[1:])
        for k in range(3):
            e = np.zeros(3); e[k] = 1
            self.cross[k] = np.stack([e[1] * X[2] - e[2] * X[1], e[2] * X[0] - e[0] * X[2],
                                      e[0] * X[1] - e[1] * X[0]])
        cg = cp.arange(D, dtype=cp.float64) - D // 2
        Z, Y, Xc = cp.meshgrid(cg, cg, cg, indexing="ij")
        self.xi = cp.stack([Z, Y, Xc])            # Fourier coordinates (fftshifted)
        kf = cp.fft.fftfreq(D) * 2 * math.pi      # angular frequencies for the spectral derivative of a rotated particle
        self.ik = [1j * kf.reshape([D if a == ax else 1 for a in range(3)]) for ax in range(3)]

    # ---- how the particles are held (objective.gpu, objective.stream) ------
    def _prepare(self):
        """Host-side setup before the rotator is made."""

    def _make_rotator(self):
        raise NotImplementedError

    def _sums(self, R, tau):
        """(res, rotated particles or None, masks or None, P2 or None) at poses R and shifts tau."""
        raise NotImplementedError

    def _grad_particles(self, s0, s1, R, state):
        """Particles s0..s1-1 rotated to R[s0:s1] (GPU, float64), for the gradient."""
        raise NotImplementedError

    def _grad_masks(self, s0, s1, R, state):
        """The wedge weights of particles s0..s1-1 at R[s0:s1] (GPU), for the gradient."""
        raise NotImplementedError

    def fingerprint_head(self, n, v, alpha_t0, mask_kind, sphere_width):
        """The start of `run`'s checkpoint fingerprint (the text of the earlier versions, so their checkpoints resume)."""
        return (f"{self.FP_NAME}|n{n}|shells{self.shell_range[0]}-{self.shell_range[1]}|{sorted(v.items())}|at{alpha_t0}|"
                f"{mask_kind}|sw{sphere_width}")

    # ---- GPU memory ---------------------------------------------------------
    def release_gpu(self):
        """Free the large GPU arrays (the spline coefficients, (2D)^3 per particle, and the memory pool's cached blocks), so that
        another objective can use the GPU; `rebuild_gpu` makes the coefficients again."""
        self.rot.release()
        if hasattr(self, "cross_cp"):
            del self.cross_cp
        self.cp.get_default_memory_pool().free_all_blocks()

    def rebuild_gpu(self):
        """Makes the coefficients again (the same particles and sphere, the same deterministic spline filter)."""
        self.rot = self._make_rotator()

    # ---- evaluation -------------------------------------------------------
    def set_shells(self, K):
        """The objective's shells 1..K from now on (a rise of K inside a pass: k_selection.kratchet.KRatchet.apply)."""
        self.shell_range = (1, int(K) + 1)

    def masks(self, R):
        """geometry.wedge_masks.WedgeMasks.weights(R, 'soft') for every pose, kept on the GPU (float32)."""
        cp = self.cp
        W, D = self.W, self.D
        th = math.radians(self.half_angle)
        out = cp.empty((len(R),) + (D,) * 3, dtype=cp.float32)
        for i, Ri in enumerate(R):
            q = cp.asarray(Ri) @ W.xi
            rad = cp.sqrt((q * q).sum(0))
            a0, a2 = cp.abs(q[0]), cp.abs(q[2])
            ang = cp.arctan2(a0, a2)
            rho = cp.sqrt(a0 * a0 + a2 * a2)
            d = rho * (ang - th)
            t = cp.clip((d + W.h) / (2 * W.h), 0, 1)
            out[i] = ((0.5 + 0.5 * cp.cos(math.pi * t)) * (rad <= mm.R_MAX)).reshape((D,) * 3).astype(cp.float32)
        return out

    def phase(self, tau):
        """phi(xi) = exp(-2 pi i xi . tau / D) for each row of tau (voxels): (n, D, D, D), fftshifted like the sums."""
        cp = self.cp
        t = cp.asarray(np.asarray(tau, dtype=np.float64).reshape(-1, 3))
        return cp.exp((-2j * math.pi / self.D) * cp.einsum("ba,axyz->bxyz", t, self.xi))

    def sums_shift(self, P, M, tau, acc=None):
        """ShellSFSC.sums with every particle's transform multiplied by its phase ramp; the same operations in the same order
        otherwise, so tau = 0 (phases exactly 1) gives the same numbers.
        acc: the sums so far, added to in place (stream batches; same order of additions as one call)."""
        cp = self.cp
        S, D = self.S, self.D
        if acc is None:
            sum_v = cp.zeros((D, D, D), dtype=cp.complex128)
            prod = cp.zeros((D, D, D), dtype=cp.float64)
            msum = cp.zeros((D, D, D), dtype=cp.float64 if self.weighted else cp.int32)
        else:
            sum_v, prod, msum = acc["sum_v"], acc["prod_sum_v"], acc["mask_sum"]
        sph = cp.asarray(self.sph)
        for s in range(0, len(P), S.bs):
            p = cp.asarray(P[s:s + S.bs], dtype=cp.float64)
            p = p * sph[None]
            m = cp.asarray(M[s:s + S.bs])
            v = cp.fft.fftshift(cp.fft.fftn(p, axes=(-3, -2, -1)), axes=(-3, -2, -1))
            v = v * self.phase(tau[s:s + S.bs])
            if self.weighted:
                w = m.astype(cp.float64)
                sum_v += cp.sum(v * w, axis=0)
                prod += cp.sum((cp.abs(v) ** 2) * w, axis=0)
                msum += cp.sum(w, axis=0)
                del w
            else:
                mb = m >= 0.5
                v[~mb] = 0.0
                sum_v += cp.sum(v, axis=0)
                prod += cp.sum(cp.abs(v) ** 2, axis=0, dtype=cp.float64)
                msum += cp.sum(mb, axis=0)
                del mb
            del p, m, v
        return dict(sum_v=sum_v, prod_sum_v=prod, mask_sum=msum)

    def _shells_of(self, res, P2, ok_fixed):
        """The per-shell values of the sums res (`shells`; ShellSFSC.shells when nothing is changed)."""
        return self.S.shells(res) if self.default and ok_fixed is None else self.shells(res, P2, ok_fixed)

    def evaluate(self, R, ok_fixed=None, tau=None):
        """Returns (J, state). ok_fixed: a valid-voxel set to use instead of M >= 2 (to freeze it in a finite difference).
        tau: shifts (n, 3) in voxels, or None (no shifts)."""
        res, Prot, M, P2 = self._sums(R, tau)
        sh = self._shells_of(res, P2, ok_fixed)
        z = sh["zeta"]
        val = z if self.transform == "sfsc" else g_of(np.asarray(sh["eta"], dtype=np.float64), self.transform)
        return float(val[self.shell_range[0]:self.shell_range[1]].sum()), dict(P=Prot, M=M, res=res, zeta=z, P2=P2, sh=sh)

    def sum_sq(self, M, bs=5):
        """P = sum_i m_i^2 per voxel (for the weights "noise" and "both")."""
        cp = self.cp
        out = cp.zeros((self.D,) * 3, dtype=cp.float64)
        for s in range(0, len(M), bs):
            m = cp.asarray(M[s:s + bs], dtype=cp.float64)
            out += cp.sum(m * m, axis=0)
            del m
        return out

    def gate_of(self, ms):
        """gamma(M) and gamma'(M) on the voxels; the hard gate is 1 on M >= 2 and has no derivative, the smooth gate is
        1/2 - 1/2 cos(pi clip(M - 2, 0, 1))."""
        cp = self.cp
        if self.gate == "hard":
            return (ms >= 2).astype(cp.float64), None
        u = cp.clip(ms - 2.0, 0.0, 1.0)
        return 0.5 - 0.5 * cp.cos(math.pi * u), cp.where((ms > 2) & (ms < 3), 0.5 * math.pi * cp.sin(math.pi * (ms - 2.0)), 0.0)

    def valid(self, ms):
        return ((ms >= 2) if self.gate == "hard" else (ms > 2)) & (self.S.shell_idx >= 0)

    def shells(self, res, P2=None, ok_fixed=None):
        """ShellSFSC.shells with the options `weights` ("current": a = |T|^2 / M, b over M - 1 | "noise": b over M - P / M |
        "both": also a = |T|^2 / P), the gate, and optionally a fixed valid set. Returns also the valid set."""
        cp = self.cp
        sv, ps = res["sum_v"], res["prod_sum_v"]
        ms = res["mask_sum"].astype(cp.float64)
        ok = self.valid(ms) if ok_fixed is None else ok_fixed
        msd = cp.where(ok, ms, 1.0)
        t2 = cp.abs(sv) ** 2
        num = ps - t2 / msd
        if self.weights == "current":
            a, den = t2 / msd, msd - 1.0
        else:
            Pd = cp.where(ok, P2, 1.0)
            a, den = (t2 / msd if self.weights == "noise" else t2 / Pd), msd - Pd / msd
        b = num / den
        gam, _ = self.gate_of(ms)
        if self.gate == "hard":
            gam = cp.ones_like(ms)
        idx = self.S.shell_idx[ok]
        A, B = (np.zeros(self.S.n_shells) if idx.size == 0 else      # no valid voxel (the smooth gate with N <= 2)
                cp.asnumpy(cp.bincount(idx, weights=(gam * x)[ok], minlength=self.S.n_shells)) for x in (a, b))
        eta = np.where(B > 0, A / np.where(B > 0, B, 1.0), 0.0)
        return dict(A=A, B=B, eta=eta, zeta=eta / (2.0 + eta), ok=ok)

    # ---- exact gradient -------------------------------------------------
    def _mask_weight_grad_batch(self, Rb):
        """d w / d w_k of the soft wedge weights for a batch of poses: (b, 3, D, D, D) on the GPU."""
        cp = self.cp
        if not hasattr(self, "ex_cp"):
            ex = []
            for k in range(3):
                e = cp.zeros(3); e[k] = 1
                ex.append(cp.stack([e[1] * self.xi[2] - e[2] * self.xi[1], e[2] * self.xi[0] - e[0] * self.xi[2],
                                    e[0] * self.xi[1] - e[1] * self.xi[0]]))
            self.ex_cp = cp.stack(ex)                        # (3, 3, D, D, D): k, component
        Rg = cp.asarray(np.asarray(Rb, dtype=np.float64))
        q = cp.einsum("bij,jxyz->bixyz", Rg, self.xi)
        q0, q2 = q[:, 0], q[:, 2]
        a0, a2 = cp.abs(q0), cp.abs(q2)
        rho = cp.sqrt(a0 * a0 + a2 * a2)
        safe = cp.where(rho > 0, rho, 1.0)
        th = math.radians(self.half_angle)
        phi = cp.arctan2(a0, a2)
        d = rho * (phi - th)
        h = self.W.h
        t = (d + h) / (2 * h)
        ramp = (t > 0) & (t < 1) & (rho > 0) & (cp.sqrt((q * q).sum(1)) <= mm.R_MAX)
        dwdd = cp.where(ramp, -0.5 * math.pi / (2 * h) * cp.sin(math.pi * t), 0.0)
        g0 = (phi - th) * q0 / safe + cp.sign(q0) * a2 / safe
        g2 = (phi - th) * q2 / safe - cp.sign(q2) * a0 / safe
        del q, a0, a2, rho, safe, phi, d, t, ramp
        v = cp.einsum("bij,kjxyz->bkixyz", Rg, self.ex_cp)     # R (e_k x xi): (b, k, component, ...)
        return dwdd[:, None] * (g0[:, None] * v[:, :, 0] + g2[:, None] * v[:, :, 2])

    def gradient(self, R, state, tau=None):
        """The rotation gradient (n, 3); with tau also the shift gradient: returns (g_rot, g_tau)."""
        return self._gradient(R, state, tau)

    def _voxel_weights(self, sh, ok, tau):
        """The per-voxel factors fac_s / B_s and fac_s eta_s / B_s of each voxel's shell s on the shells 1..K (wA, wB), and on the
        shift gradient's shells (wAt, wBt; shift_ctl shells; None without shifts). sh: the per-shell values, ok: valid voxels."""
        cp, S = self.cp, self.S
        eta, B = sh["eta"], np.where(sh["B"] > 0, sh["B"], np.inf)
        fac = dg_of(np.asarray(eta, dtype=np.float64), self.transform)
        lo, hi = self.shell_range
        si = cp.where(S.shell_idx >= 0, S.shell_idx, 0)

        def vox_w(hi_):
            sel = np.zeros(S.n_shells); sel[lo:hi_] = 1.0
            wa, wb = cp.asarray(sel * fac / B), cp.asarray(sel * fac * eta / B)
            return cp.where(ok, wa[si], 0.0), cp.where(ok, wb[si], 0.0)
        wA, wB = vox_w(hi)
        wAt, wBt = vox_w(min(hi, ((hi - 1) // 2 + 1) if getattr(self, "shift_half", False)   # half of the current K
                                 else getattr(self, "shift_hi", hi))) if tau is not None else (None, None)
        return wA, wB, wAt, wBt

    def _transforms(self, Pb, ik):
        """For a batch of rotated particles Pb (b, D, D, D): dF/dw_k (b, 3, D, D, D), the transforms of the sphered spectral
        derivatives along e_k x o, and F (b, D, D, D), the transforms of the sphered particles (both fftshifted, no phases)."""
        cp = self.cp
        sph = self.sph_cp
        V = cp.fft.fftn(Pb, axes=(1, 2, 3))
        v = cp.real(cp.fft.ifftn(V[:, None] * ik[None], axes=(2, 3, 4)))          # (b, a, ...): spectral derivative
        del V
        dW = cp.einsum("baxyz,kaxyz->bkxyz", v, self.cross_cp)
        del v
        dFall = cp.fft.fftshift(cp.fft.fftn(dW * sph, axes=(2, 3, 4)), axes=(2, 3, 4))
        del dW
        F = cp.fft.fftshift(cp.fft.fftn(Pb * sph, axes=(1, 2, 3)), axes=(1, 2, 3))
        return dFall, F

    def _gradient(self, R, state, tau=None):
        """The gradient for soft masks, current weights and hard gate, batched over self.gbatch particles. Each particle's voxel
        terms are summed over voxels with the per-shell factors fac_s / B_s and fac_s eta_s / B_s as per-voxel weights (the same
        sum as summing per shell first and then over shells, in a different order). The batch's rotated particles and masks come
        from `_grad_particles` and `_grad_masks` (objective.gpu: as `evaluate` stored them; objective.stream: made again)."""
        cp = self.cp
        S, res = self.S, state["res"]
        sv, pr = res["sum_v"], res["prod_sum_v"]
        ms = res["mask_sum"].astype(cp.float64)
        ok = (ms >= 2) & (S.shell_idx >= 0)
        msd = cp.where(ok, ms, 1.0)
        m1 = cp.where(ok, ms - 1, 1.0)
        a2 = cp.abs(sv) ** 2
        num_b = pr - a2 / msd
        wA, wB, wAt, wBt = self._voxel_weights(S.shells(res), ok, tau)
        svc = cp.conj(sv)
        ik = cp.stack([cp.broadcast_to(self.ik[a], (self.D,) * 3) for a in range(3)])
        g_rot = cp.zeros((self.n, 3))
        g_t = cp.zeros((self.n, 3)) if tau is not None else None
        if not hasattr(self, "cross_cp"):
            self.cross_cp = cp.asarray(self.cross)
        for s0 in range(0, self.n, self.gbatch):
            s1 = min(self.n, s0 + self.gbatch)
            Pb = self._grad_particles(s0, s1, R, state)
            dFall, F = self._transforms(Pb, ik)
            if tau is not None:
                ph = self.phase(tau[s0:s1])
                F = F * ph
                dFall = dFall * ph[:, None]
                del ph
            w = self._grad_masks(s0, s1, R, state).astype(cp.float64)
            dw = self._mask_weight_grad_batch(R[s0:s1])
            dS = w[:, None] * dFall + F[:, None] * dw
            dP = w[:, None] * 2 * cp.real(cp.conj(F)[:, None] * dFall) + (cp.abs(F) ** 2)[:, None] * dw
            del dFall
            d_a2 = 2 * cp.real(svc * dS)
            del dS
            dA = d_a2 / msd - a2 * dw / msd ** 2
            dB = (dP - dA) / m1 - num_b * dw / m1 ** 2
            del d_a2, dP, dw
            g_rot[s0:s1] = (wA * dA - wB * dB).sum(axis=(2, 3, 4))
            del dA, dB
            if tau is not None:
                im = cp.imag(svc * F) * w
                for a in range(3):
                    dA_t = (4 * math.pi / self.D) * self.xi[a] * im / msd
                    dB_t = -dA_t / m1
                    g_t[s0:s1, a] = (wAt * dA_t - wBt * dB_t).sum(axis=(1, 2, 3))
                del im
            del F, w
        return cp.asnumpy(g_rot) if tau is None else (cp.asnumpy(g_rot), cp.asnumpy(g_t))


# ---------------------------------------------------------------------------
def gauge_project(x, B):
    """Remove the mean of x (rows) along the gauge directions B (3 x k; None: all directions)."""
    return x - x.mean(0) if B is None else x - (x.mean(0) @ B) @ B.T


def adam_step(s, r, g, prev, alpha, t, v, free=None):
    """One trial step: transport the first moment, update the moments, form the step and, optionally (variant project_step),
    remove its mean. Returns (step, sT, rT, common), common = |mean step| before any projection (radians)."""
    import cupy as cp
    from sfsc_refine.optimise.transport import so3_parallel_transport
    # so3_parallel_transport(eta, xi) = exp(eta/2) xi; transport "fixed" passes -prev
    sign = 1.0 if v["transport"] == "coded" else -1.0
    s_tr = cp.asnumpy(so3_parallel_transport(cp.asarray(sign * prev), cp.asarray(s)))
    sT = RHO1 * s_tr + (1 - RHO1) * g
    if v["second_moment"] == "scalar":            # Becigneul & Ganea: one scalar per factor; /3 keeps the first step at sqrt(3) alpha
        rT = RHO2 * r + (1 - RHO2) * (g ** 2).sum(1, keepdims=True) / 3
    else:
        rT = RHO2 * r + (1 - RHO2) * g ** 2
    step = alpha * (sT / (1 - RHO1 ** t)) / (np.sqrt(rT / (1 - RHO2 ** t)) + EPS)
    common = float(np.linalg.norm(step.mean(0)))
    if v["project_step"]:
        step = step - step.mean(0) if free is None else gauge_project(step, free)
    return step, sT, rT, common


def adam_step_t(s, r, g, alpha, t, free=None):
    """One trial shift step: Adam on R^3 per particle, no transport (the reference frame is fixed),
    the mean step removed (the exact gauge of a common shift). Returns (step, sT, rT, common), common = |mean step| before
    the projection (voxels)."""
    sT = RHO1 * s + (1 - RHO1) * g
    rT = RHO2 * r + (1 - RHO2) * g ** 2
    step = alpha * (sT / (1 - RHO1 ** t)) / (np.sqrt(rT / (1 - RHO2 ** t)) + EPS)
    common = float(np.linalg.norm(step.mean(0)))
    return (step - step.mean(0) if free is None else gauge_project(step, free)), sT, rT, common


def run(objective_class, P, mask, R_start, outdir, maxIter=100, maxRejectStreak=20, mask_kind=MASK_KIND,
        log=print, variant=None, tau_start=None, alpha_t0=ALPHA_T0, return_tau=False, ckpt=None, ckpt_every=5, sphere_width=None,
        prior=None, shift_ctl=None, k_update=None, settings=None):
    """Runs the optimisation with the objective objective_class (objective.gpu.Objective or objective.stream.Objective) and
    returns (R, val_list, max_val_list, accepted), with tau as a fifth value if return_tau.
    P: particles (n, D, D, D); R_start: start rotations (n, 3, 3); mask is not used by this objective; outdir receives
    algorithm_logs.json. variant overrides VARIANT (module docstring); with variant["translation"] True, tau_start (n, 3 voxels,
    default 0) is the start of the shifts and alpha_t0 the first shift step.
    ckpt: a checkpoint file (`optimise.checkpoint`); every ckpt_every accepted steps the whole state is saved (poses, shifts, both
    Adams' moments, step sizes, counters, the J histories), and a run started with an existing checkpoint of the same fingerprint
    (particles, shells, switches) continues from it; the gradient is recomputed at the saved poses.
    prior: None, or dict(s_r_deg, s_t_vox, lam, R_anchor, tau_anchor): the run maximises J - P,
    P = (lam / 2n) sum_i (|log(R_a,i^T R_i)|^2 / s_r^2 + |tau_i - tau_a,i|^2 / s_t^2) (rotation angle in radians); gradient
    -(lam / n) theta_i / s_r^2 and -(lam / n)(tau_i - tau_a,i) / s_t^2, theta_i = log(R_a,i^T R_i) (for the right perturbation
    R exp(w), d|theta|^2 / dw = 2 J_r^-1(theta)^T theta = 2 theta). The values in val_list are J - P; the logs hold J and P apart.
    s_r_deg None leaves only the shift term.
    shift_ctl: None or dict with any of shells (the shift gradient over shells 1..shells only, or "half"), freeze_after (no shift
    step after that many accepted steps), rmax (every trial |tau_i - tau_start,i| clamped to rmax voxels).
    k_update: None or a k_selection.kratchet.KRatchet (Dynamic K); at every due accepted step (every N) and at every stop it
    measures K at the current poses with RELION and may raise K (Objective.set_shells); the current poses are then re-scored and
    that J becomes the acceptance baseline (a rise at a stop cancels the stop); its state goes into the checkpoint.
    settings: objective.settings.RunSettings (None: the defaults); the run's objective keeps it."""
    import cupy as cp
    from sfsc_refine.optimise.so3 import so3_exp_map
    v = dict(VARIANT, **(variant or {}))
    assert set(v) == set(VARIANT), v
    t0 = time.time()
    obj = objective_class(P, mask, mask_kind, weights=v["weights"], gate=v["gate"], grad_fields=v["grad_fields"],
                          transform=v["transform"], sphere_width=sphere_width, settings=settings)
    if k_update is not None:                           # a rise of K in this run sets this objective's shells (KRatchet.apply),
        k_update.objective = obj                       # also when a checkpoint resume below restores K; cleared by run_pass
    if k_update is not None and getattr(k_update, "turn", None) is not None:   # two halves take turns on the GPU
        # the ratchet frees and rebuilds the GPU arrays; optimise.passes.run_pass clears these at the pass end (otherwise they
        # keep each pass's objective alive)
        k_update.gpu_release, k_update.gpu_rebuild = obj.release_gpu, obj.rebuild_gpu
    assert v["step_rule"] in ("reset", "grow")
    log(f"[ga] objective prepared in {time.time() - t0:.0f}s (arm {ARM}, mask {mask_kind}, "
        f"shells {obj.shell_range[0]}-{obj.shell_range[1] - 1}, alpha0 {ALPHA0:.4f}; variant {v})")
    from sfsc_refine.optimise import checkpoint as ckpt_mod
    R = np.asarray(R_start, dtype=np.float64).copy()
    n = len(R)
    trans = bool(v["translation"])
    tau = (np.zeros((n, 3)) if tau_start is None else np.asarray(tau_start, dtype=np.float64).copy()) if trans else None
    tau_c0 = None if tau is None else tau.copy()          # the start shifts (before any checkpoint resume), for shift_ctl rmax
    s = np.zeros((n, 3)); r = np.zeros((n, 1) if v["second_moment"] == "scalar" else (n, 3)); prev = np.zeros((n, 3))
    alpha, halvings, streak, k, t = ALPHA0, 0, 0, 0, 1
    st_, rt_, alpha_t = (np.zeros((n, 3)), np.zeros((n, 3)), alpha_t0) if trans else (None, None, None)
    logs = {}
    val_list = max_val_list = None
    fp = obj.fingerprint_head(n, v, alpha_t0, mask_kind, sphere_width)
    if k_update is not None:                           # the K ratchet
        fp += k_update.fingerprint
    if shift_ctl:                                      # shift controls
        if shift_ctl.get("shells") is not None:
            if shift_ctl["shells"] == "half":             # the shift limit follows K (it rises when K rises)
                obj.shift_half = True
            else:
                obj.shift_hi = int(shift_ctl["shells"]) + 1
        fp += f"|shiftctl{sorted(shift_ctl.items())}"
        log(f"[ga] shift controls: {shift_ctl}")
    if prior is not None:                              # the pose prior
        from scipy.spatial.transform import Rotation as _Rot
        pr_sr = None if prior.get("s_r_deg") is None else math.radians(float(prior["s_r_deg"]))     # None: shifts only
        pr_st, pr_lam = float(prior["s_t_vox"]), float(prior["lam"])
        Ra = np.asarray(prior["R_anchor"], dtype=np.float64)
        ta_ = None if prior.get("tau_anchor") is None else np.asarray(prior["tau_anchor"], dtype=np.float64)
        fp += f"|prior{prior['s_r_deg']},{prior['s_t_vox']},{prior['lam']}|Ra {round(float(Ra.sum()), 9)}"
        log(f"[ga] pose prior: s_r {prior['s_r_deg']} deg, s_t {prior['s_t_vox']} vox, lam {pr_lam}")

    def penalty(R, tau):
        """(P, dP/dw per particle (n, 3), dP/dtau (n, 3) or None) of the pose prior; zeros without a prior."""
        if prior is None:
            return 0.0, 0.0, 0.0
        th = _Rot.from_matrix(np.einsum("nji,njk->nik", Ra, R)).as_rotvec()
        P_ = 0.0 if pr_sr is None else (pr_lam / (2 * n)) * float((th ** 2).sum()) / pr_sr ** 2
        gr_ = np.zeros_like(th) if pr_sr is None else (pr_lam / n) * th / pr_sr ** 2
        gt_ = None
        if tau is not None and ta_ is not None:
            dt = tau - ta_
            P_ += (pr_lam / (2 * n)) * float((dt ** 2).sum()) / pr_st ** 2
            gt_ = (pr_lam / n) * dt / pr_st ** 2
        return P_, gr_, gt_
    c = ckpt_mod.load(ckpt, fp) if ckpt else None
    if c is not None:                                  # resume (the state right after the accepted step it was saved at)
        R, s, r, prev = c["R"], c["s"], c["r"], c["prev"]
        alpha, halvings, streak, k, t = float(c["alpha"]), int(c["halvings"]), int(c["streak"]), int(c["k"]), int(c["t"])
        if trans:
            tau, st_, rt_, alpha_t = c["tau"], c["st"], c["rt"], float(c["alpha_t"])
        val_list, max_val_list = c["val_list"], c["max_val_list"]
        try:
            logs = {int(a): b for a, b in json.load(open(os.path.join(outdir, "algorithm_logs.json"))).items()}
        except (OSError, ValueError):
            logs = {}
        if k_update is not None and c.get("kr") is not None:   # K, weights and the ratchet's history as saved
            k_update.restore(json.loads(str(c["kr"])))
        log(f"[ga] resumed from the checkpoint: {k} accepted steps, {len(val_list)} evaluations")
    if c is not None and int(c.get("done", 0)):        # the run had finished: return its result
        log("[ga] the checkpoint is of a finished run: returned as saved")
        return (R, val_list, max_val_list, k, tau) if return_tau else (R, val_list, max_val_list, k)
    val, state = obj.evaluate(R, tau=tau)
    val = val - penalty(R, tau)[0]                    # J - P (P = 0 without a prior)
    if val_list is None:
        val_list, max_val_list = [val], [val]

    def grad(R, state):
        out = obj.gradient(R, state, tau)
        g_, gt_ = out if trans else (out, None)
        if prior is not None:                         # minus the prior's gradient
            _, pgr, pgt = penalty(R, tau)
            g_ = g_ - pgr
            if gt_ is not None and pgt is not None:
                gt_ = gt_ - pgt
        return g_, gt_

    def k_rise_at_stop():
        """Dynamic K at a stop point: K measured at the converged poses; True = K rose (the stop is cancelled). Never with a fixed
        K (k_update.every == 0)."""
        if k_update is None or k_update.every == 0:
            return False
        k_update.where = (k_update.where[0], k)
        return k_update.check(R, tau, final=True)

    def rescored():
        """After a rise at a stop point: J at the current poses on the new shells (the new baseline) and the gradient there."""
        vb_, st_b = obj.evaluate(R, tau=tau)
        vb_ = vb_ - penalty(R, tau)[0]
        g_, gt_ = grad(R, st_b)
        g_ = gauge_project(g_, None)
        if trans:
            gt_ = gauge_project(gt_, None)
        return vb_, st_b, g_, gt_
    g, gt = grad(R, state)
    gauge = float(np.linalg.norm(g.sum(0)) / np.linalg.norm(g, axis=1).sum())      # gauge share of the raw gradient
    g = gauge_project(g, None)
    if trans:
        gauge_t = float(np.linalg.norm(gt.sum(0)) / max(np.linalg.norm(gt, axis=1).sum(), 1e-300))
        gt = gauge_project(gt, None)
    while k < maxIter:
        step, sT, rT, common = adam_step(s, r, g, prev, alpha, t, v)
        Rn = R @ cp.asnumpy(so3_exp_map(cp.asarray(step)))
        taun = None
        if trans:
            dtau, stT, rtT, common_t = adam_step_t(st_, rt_, gt, alpha_t, t)
            if shift_ctl and shift_ctl.get("freeze_after") is not None and k >= int(shift_ctl["freeze_after"]):
                dtau = np.zeros_like(dtau)              # shifts frozen after freeze_after accepted steps
            taun = tau + dtau
            if shift_ctl and shift_ctl.get("rmax") is not None:   # |tau - tau_start| <= rmax (projection onto the ball)
                dv = taun - tau_c0
                nr = np.linalg.norm(dv, axis=1, keepdims=True)
                taun = tau_c0 + dv * np.minimum(1.0, float(shift_ctl["rmax"]) / np.maximum(nr, 1e-300))
                dtau = taun - tau
        vn, sn = obj.evaluate(Rn, tau=taun)
        Jn = vn
        Pn = penalty(Rn, taun)[0]
        vn = vn - Pn                                  # J - P
        val_list.append(vn)
        if vn > max_val_list[-1]:
            k += 1; t += 1; streak = 0
            R, state, s, r, prev = Rn, sn, sT, rT, step
            if trans:
                tau, st_, rt_ = taun, stT, rtT
            if alpha < ALPHA0 and v["step_rule"] == "reset":
                alpha, halvings = ALPHA0, 0
                if trans:
                    alpha_t = alpha_t0
            elif alpha < ALPHA0:                  # "grow": one halving undone per accepted step
                alpha, halvings = min(ALPHA0, 2 * alpha), max(0, halvings - 1)
                if trans:
                    alpha_t = min(alpha_t0, 2 * alpha_t)
            max_val_list.append(vn)
            z = sn["zeta"]
            logs[k] = dict(iteration=k, valueSFSC=vn, MaxSFSCValue=vn, RList=R.tolist(),
                           mean_step_deg=float(np.degrees(np.linalg.norm(step, axis=1)).mean()),
                           # mean angle of the rotations (deg) and mean gradient norm
                           mean_rotation_angle_deg=float(oc.angle_deg(R).mean()),
                           mean_grad_rot=float(np.linalg.norm(g, axis=1).mean()),
                           # diagnostics: gauge share of the raw gradient this step used; common part of the step
                           # before / after projection (deg); J over the objective's shells and over the shells above K
                           gauge_grad=gauge, step_common_deg=math.degrees(common),
                           step_common_after_deg=math.degrees(float(np.linalg.norm(step.mean(0)))),
                           J_1_K=float(z[obj.shell_range[0]:obj.shell_range[1]].sum()), J_above_K=float(z[obj.shell_range[1]:].sum()))
            if prior is not None:                     # J and the prior penalty apart
                logs[k].update(J=float(Jn), prior_penalty=float(Pn))
            if trans:                             # the shifts, their step and the gauge diagnostics
                logs[k].update(TList=tau.tolist(), mean_shift_step_vox=float(np.linalg.norm(dtau, axis=1).mean()),
                               shift_step_common_vox=common_t, gauge_grad_t=gauge_t, alpha_t=alpha_t)
            if k_update is not None and k_update.due(k):   # the K ratchet; a rise re-scores the poses, the new baseline
                k_update.where = (k_update.where[0], k)
                if k_update.check(R, tau):
                    vb, state = obj.evaluate(R, tau=tau)
                    vb = vb - penalty(R, tau)[0]
                    val_list.append(vb)
                    max_val_list[-1] = vb
                    logs[k].update(J_after_K_change=float(vb))
                logs[k].update(K=int(k_update.K))
            with open(os.path.join(outdir, "algorithm_logs.json"), "w") as f:
                json.dump(logs, f)
            if ckpt and k % ckpt_every == 0:
                ckpt_mod.save(ckpt, fp, R=R, tau=tau, s=s, r=r, prev=prev, st=st_, rt=rt_, alpha=alpha, alpha_t=alpha_t,
                              halvings=halvings, streak=streak, k=k, t=t, val_list=list(val_list), max_val_list=list(max_val_list),
                              **({} if k_update is None else dict(kr=np.asarray(json.dumps(k_update.state())))))
            g, gt = grad(R, state)
            gauge = float(np.linalg.norm(g.sum(0)) / np.linalg.norm(g, axis=1).sum())
            g = gauge_project(g, None)
            if trans:
                gauge_t = float(np.linalg.norm(gt.sum(0)) / max(np.linalg.norm(gt, axis=1).sum(), 1e-300))
                gt = gauge_project(gt, None)
            log(f"[ga] accepted {k}: SFSC {vn:.5f}, mean step "
                f"{logs[k]['mean_step_deg']:.4f} deg" + (f", mean shift step {logs[k]['mean_shift_step_vox']:.4f} vox" if trans else "")
                + f" [{time.time() - t0:.0f}s]")
            if v["stop_rel"] is not None and len(max_val_list) > 1:
                acc = [x for a, x in zip(max_val_list, max_val_list[1:]) if x > a]      # J after each accepted step
                if len(acc) > 10 and acc[-1] - acc[-11] < float(v["stop_rel"]) * abs(acc[-1]):
                    if k_rise_at_stop():                  # K rose at the converged poses: continue on the new shells
                        vb, state, g, gt = rescored()
                        val_list.append(vb)
                        max_val_list[-1] = vb
                        logs[k].update(K=int(k_update.K), J_after_K_change=float(vb), K_rose_at_stop=True)
                        alpha, halvings, streak = ALPHA0, 0, 0
                        if trans:
                            alpha_t = alpha_t0
                        log(f"[ga] stop cancelled: K rose to {k_update.K} at the converged poses; J {vb:.5f} on the new shells")
                        continue
                    log(f"[ga] stop: the last 10 accepted steps raised J by {acc[-1] - acc[-11]:.3g} (< {v['stop_rel']} x |J|)")
                    break
        else:
            sn = None                     # the rejected candidate's state (on the GPU path its rotated particles and masks) is
                                          # not needed again: freed before the next evaluation builds another one
            max_val_list.append(max_val_list[-1])
            streak += 1
            alpha *= 0.5; halvings += 1
            if trans:
                alpha_t *= 0.5
            if halvings >= N_HALVINGS or streak >= maxRejectStreak:
                if k_rise_at_stop():                      # K rose at the converged poses: continue on the new shells
                    vb, state, g, gt = rescored()
                    val_list.append(vb)
                    max_val_list[-1] = vb
                    alpha, halvings, streak = ALPHA0, 0, 0
                    if trans:
                        alpha_t = alpha_t0
                    log(f"[ga] stop cancelled: K rose to {k_update.K} at the converged poses; J {vb:.5f} on the new shells")
                    continue
                log(f"[ga] stop: {halvings} halvings without improvement")
                break
    if ckpt:                                           # the finished state, marked done
        ckpt_mod.save(ckpt, fp, R=R, tau=tau, s=s, r=r, prev=prev, st=st_, rt=rt_, alpha=alpha, alpha_t=alpha_t, halvings=halvings,
                      streak=streak, k=k, t=t, val_list=list(val_list), max_val_list=list(max_val_list), done=1,
                      **({} if k_update is None else dict(kr=np.asarray(json.dumps(k_update.state())))))
    if return_tau:
        return R, val_list, max_val_list, k, tau
    return R, val_list, max_val_list, k
