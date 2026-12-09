#!/usr/bin/env python3
"""Reference SFSC objective with its exact analytic gradient and a Riemannian Adam optimiser, with a shift per particle (GPU,
cupy).

This is the plain form of the optimiser that `objective.fast` extends: the same objective, gradient, update and acceptance rules,
without the memory and speed switches (grad_fields, transform, step_rule, stop_rel), point-group symmetry, soft poses, pose prior
and shift controls. The module provides:
  Objective             evaluation of J and its gradient with respect to the rotations (and shifts) of all particles
  adam_step, adam_step_t   the update rules
  run                   the optimisation loop (acceptance rule, step halving, checkpoints, logs)
Its file name is listed in the provenance records of the pipelines that use `objective.fast`.

Objective
  * particles rotated by `os2o3` (2x Fourier oversampling + cubic), with the soft sphere applied before and after rotation;
  * wedge masks from `geometry.wedge_masks` (MASK_KIND), used as weights if soft;
  * SFSC (defined in `objective.shell_sfsc`) summed over shells 1-45 (shell 0, the DC voxel, is excluded).

Gradient: per particle, with respect to right perturbations R_i -> R_i exp(w),
  dF_i = FFT(S . sum_j (d_j u_i)(R_i o) [R_i (e_k x o)]_j),
the spectral gradient of the pre-sphered source u_i rotated by the same interpolation. With per-voxel sums sv = sum w F,
pr = sum w |F|^2, ms = sum w,
  A = sum |sv|^2 / ms,   B = sum (pr - |sv|^2/ms) / (ms - 1),
and d(zeta_r) = 2/(2+eta_r)^2 (dA_r - eta_r dB_r) / B_r, differentiated in full (generalised to weights). For a soft mask the
derivative of the mask weights is included; for a binary mask it is not (it is a sum of delta functions on the wedge boundary).
The gauge direction is projected out: a common right rotation leaves SFSC unchanged, so the gradients must sum to zero, and the
mean is removed.

Update: Adam moments with rho1 = 0.91, rho2 = 0.95, parallel transport of the first moment, R <- R exp(step). A trial step is
accepted only if J improves, otherwise the step size is halved; after an acceptance the step size is restored. The run stops when
the step has been halved N_HALVINGS = 11 times (0.87 halved 11 times is below 0.0005), after maxRejectStreak consecutive
rejections, or after maxIter accepted steps. The initial step size is ALPHA0 = 0.87 / 25: the step of the earlier Riemannian Adam
implementation divides its Adam step by the number of shells it covers, 25 in its first iteration, so both start with the same
step.

Switches in VARIANT (`run(variant=...)` overrides any subset):
  transport      "coded": the first moment is transported by exp(+eta/2) (`optimise.transport.so3_parallel_transport` as it is) |
                 "fixed": by exp(-eta/2) (the sign argument passes -prev)
  project_step   False | True: subtract the mean step over particles after Adam
  gate           "hard": voxels with M >= 2 | "smooth": gamma(M) = 1/2 - 1/2 cos(pi clip(M - 2, 0, 1)) multiplies a and b, valid
                 voxels M > 2 (soft masks only)
  second_moment  "component": one per body axis | "scalar": one per particle, |g|^2 / 3
  weights        "current": a = |T|^2/M, b = (sum w|F|^2 - |T|^2/M) / (M - 1) | "noise": b over M - P/M, P = sum_i m_i^2 |
                 "both": also a = |T|^2/P (soft masks only; equal to "current" for 0/1 weights)
  translation    False | True: a shift tau_i (voxels, reference-frame array axes) per particle, applied as the phase ramp
                 phi_i(xi) = exp(-2 pi i xi . tau_i / D) to the rotated, sphered particle's transform; P and M do not change, only
                 T. The gradient with respect to tau needs no FFT. A second Adam on R^3 per particle with first step ALPHA_T0
                 voxels; one trial changes rotations and shifts together; a rejection halves both steps; the mean shift step is
                 always removed (the exact gauge of a common shift). run(..., return_tau=True) returns the shifts as a fifth
                 value; tau_start gives the start.
Diagnostics in every accepted step's log: the gauge share of the raw gradient |sum g| / sum |g|, the common part of the step
before projection, and J over shells 1-K and K+1-45 separately.

Checkpoints: with ckpt (a file, see `optimise.checkpoint`) the whole state is saved every ckpt_every accepted steps (poses,
shifts, both Adams' moments, step sizes, counters, the J histories); a run started with an existing checkpoint of the same
fingerprint (particles, shells, switches) continues from it, and the gradient is recomputed at the saved poses.

Was: sfsc_ga_trans.py.
"""
import json
import math
import os
import time

import numpy as np


from sfsc_refine.objective import shell_sfsc as oc
from sfsc_refine.geometry import interp_rotation as ir
from sfsc_refine.geometry import wedge_masks as mm

ARM = "os2o3"
MASK_KIND = "soft"            # wedge-mask kind (soft: weights in [0, 1]); recorded in every run
SPHERE_FRAC = 0.9
SHELLS = (1, 46)
ALPHA0 = 0.87 / 25
N_HALVINGS = 11
RHO1, RHO2, EPS = 0.91, 0.95, 1e-8
VARIANT = dict(transport="coded", project_step=False, gate="hard", second_moment="component", weights="current",
               translation=False)
ALPHA_T0 = 0.5                # voxels: the first shift step (a heuristic)


def spectral_grad(u):
    D = u.shape[0]
    k = np.fft.fftfreq(D) * 2 * np.pi
    U = np.fft.fftn(u)
    out = []
    for ax in range(3):
        sh = [1, 1, 1]; sh[ax] = D
        out.append(np.real(np.fft.ifftn(U * (1j * k.reshape(sh)))))
    return out


class Objective:
    def __init__(self, P, mask, mask_kind=MASK_KIND, njobs=32, gradient_fields=True, weights=None, gate=None):
        import cupy as cp
        self.cp = cp
        self.n, self.D = len(P), P.shape[-1]
        D = self.D
        self.S = oc.ShellSFSC(D)
        self.W = mm.WedgeMasks(D)
        self.kind = mask_kind
        self.weighted = mask_kind == "soft"
        self.weights = VARIANT["weights"] if weights is None else weights
        self.gate = VARIANT["gate"] if gate is None else gate
        assert self.weights in ("current", "noise", "both") and self.gate in ("hard", "smooth")
        # With 0/1 weights M is an integer and the smooth gate would drop the M = 2 voxels; weights "noise" and "both" equal
        # "current" for 0/1 weights. Both options are for the soft mask only.
        assert self.weighted or (self.weights == "current" and self.gate == "hard")
        self.default = self.weights == "current" and self.gate == "hard"
        self.file_mask = mask
        self.sph = oc.soft_sphere(D, SPHERE_FRAC)
        self.sph_cp = cp.asarray(self.sph)
        self.rot = ir.Rotator(P, ARM, pre_sphere=self.sph, njobs=njobs)
        # The three gradient components of every source, prepared once (about
        # 3x the particles' own memory).  Not needed to evaluate only.
        self.gcoef = None
        if gradient_fields:
            src = [np.asarray(p, dtype=np.float64) * self.sph for p in P]
            self.gcoef = [self.rot.prepare_fields(spectral_grad(u)) for u in src]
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

    # ---- evaluation -------------------------------------------------------
    def masks(self, R):
        return self.W.for_poses(R, self.kind, self.file_mask)

    def phase(self, tau):
        """phi(xi) = exp(-2 pi i xi . tau / D) for each row of tau (voxels): (n, D, D, D), fftshifted like the sums."""
        cp = self.cp
        t = cp.asarray(np.asarray(tau, dtype=np.float64).reshape(-1, 3))
        return cp.exp((-2j * math.pi / self.D) * cp.einsum("ba,axyz->bxyz", t, self.xi))

    def sums_shift(self, P, M, tau):
        """ShellSFSC.sums with every particle's transform multiplied by its phase ramp; the same
        operations in the same order otherwise, so tau = 0 (phases exactly 1) gives the same numbers."""
        cp = self.cp
        S, D = self.S, self.D
        sum_v = cp.zeros((D, D, D), dtype=cp.complex128)
        prod = cp.zeros((D, D, D), dtype=cp.float64)
        msum = cp.zeros((D, D, D), dtype=cp.float64 if self.weighted else cp.int32)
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

    def evaluate(self, R, ok_fixed=None, tau=None):
        """ok_fixed: a valid-voxel set to use instead of M >= 2 (to hold the valid set V fixed in a finite difference).
        tau: shifts (n, 3) in voxels, or None (no shift)."""
        Prot = self.rot.rotate_all(R)
        M = self.masks(R)
        res = self.S.sums(Prot, M, self.sph, weighted=self.weighted) if tau is None else self.sums_shift(Prot, M, tau)
        P2 = None if self.weights == "current" else self.sum_sq(M)
        sh = self.S.shells(res) if self.default and ok_fixed is None else self.shells(res, P2, ok_fixed)
        z = sh["zeta"]
        return float(z[SHELLS[0]:SHELLS[1]].sum()), dict(P=Prot, M=M, res=res, zeta=z, P2=P2, sh=sh)

    def sum_sq(self, M, bs=5):
        """P = sum_i m_i^2 per voxel (weights "noise" and "both")."""
        cp = self.cp
        out = cp.zeros((self.D,) * 3, dtype=cp.float64)
        for s in range(0, len(M), bs):
            m = cp.asarray(M[s:s + bs], dtype=cp.float64)
            out += cp.sum(m * m, axis=0)
            del m
        return out

    def gate_of(self, ms):
        """gamma(M) and gamma'(M) on the voxels; the hard gate is 1 on M >= 2 and has no derivative."""
        cp = self.cp
        if self.gate == "hard":
            return (ms >= 2).astype(cp.float64), None
        u = cp.clip(ms - 2.0, 0.0, 1.0)
        return 0.5 - 0.5 * cp.cos(math.pi * u), cp.where((ms > 2) & (ms < 3), 0.5 * math.pi * cp.sin(math.pi * (ms - 2.0)), 0.0)

    def valid(self, ms):
        return ((ms >= 2) if self.gate == "hard" else (ms > 2)) & (self.S.shell_idx >= 0)

    def shells(self, res, P2=None, ok_fixed=None):
        """ShellSFSC.shells with the options: the signal and noise terms of `weights`, the gate, and optionally a
        fixed valid set. Returns also the valid set and the per-voxel a, b."""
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
    def _mask_weight_grad(self, R):
        """d w / d w_k for the soft mask at pose R: (3, D, D, D) on the GPU."""
        cp = self.cp
        q = cp.einsum("ab,bxyz->axyz", cp.asarray(R), self.xi)
        q0, q2 = q[0], q[2]
        a0, a2 = cp.abs(q0), cp.abs(q2)
        rho = cp.sqrt(a0 * a0 + a2 * a2)
        safe = cp.where(rho > 0, rho, 1.0)
        th = math.radians(mm.HALF_ANGLE_DEG)
        phi = cp.arctan2(a0, a2)
        d = rho * (phi - th)
        h = self.W.h
        t = (d + h) / (2 * h)
        ramp = (t > 0) & (t < 1) & (rho > 0) & (cp.sqrt((q * q).sum(0)) <= mm.R_MAX)
        dwdd = cp.where(ramp, -0.5 * math.pi / (2 * h) * cp.sin(math.pi * t), 0.0)
        # grad_q d, in components (q0, q1, q2)
        g0 = (phi - th) * q0 / safe + cp.sign(q0) * a2 / safe
        g2 = (phi - th) * q2 / safe - cp.sign(q2) * a0 / safe
        out = []
        for k in range(3):
            e = cp.zeros(3); e[k] = 1
            # d(R xi)/dw_k = R (e_k x xi)
            ex = cp.stack([e[1] * self.xi[2] - e[2] * self.xi[1],
                           e[2] * self.xi[0] - e[0] * self.xi[2],
                           e[0] * self.xi[1] - e[1] * self.xi[0]])
            v = cp.einsum("ab,bxyz->axyz", cp.asarray(R), ex)
            out.append(dwdd * (g0 * v[0] + g2 * v[2]))
        return cp.stack(out)

    def gradient(self, R, state, tau=None):
        """The rotation gradient (n, 3); with tau also the shift gradient: returns (g_rot, g_tau)."""
        cp = self.cp
        S, res = self.S, state["res"]
        sv, pr = res["sum_v"], res["prod_sum_v"]
        ms = res["mask_sum"].astype(cp.float64)
        ok = (ms >= 2) & (S.shell_idx >= 0) if self.default else state["sh"]["ok"]
        idx = S.shell_idx[ok]
        msd = cp.where(ok, ms, 1.0)
        m1 = cp.where(ok, ms - 1, 1.0)
        a2 = (cp.abs(sv) ** 2)
        num_b = pr - a2 / msd
        z = state["zeta"]
        sh = S.shells(res) if self.default else state["sh"]
        eta, B = sh["eta"], np.where(sh["B"] > 0, sh["B"], np.inf)
        if not self.default:                      # options: denominators and signal term of weights "noise" / "both", smooth gate
            P2d = cp.where(ok, state["P2"], 1.0) if self.weights != "current" else None
            den = m1 if self.weights == "current" else msd - P2d / msd
            a_vox = a2 / P2d if self.weights == "both" else a2 / msd
            b_vox = num_b / den
            gam, dgam = self.gate_of(ms)
            if self.gate == "hard":
                gam = cp.ones_like(ms)
        fac = 2.0 / (2.0 + eta) ** 2
        lo, hi = SHELLS
        # rotated gradient fields for every particle (threads, CPU)
        from concurrent.futures import ThreadPoolExecutor
        G = np.empty((self.n, 3) + (self.D,) * 3)

        def one(i):
            for j in range(3):
                G[i, j] = self.rot.sample(self.gcoef[i][j], R[i])
        with ThreadPoolExecutor(max_workers=self.rot.njobs) as ex:
            list(ex.map(one, range(self.n)))
        grads = np.zeros((self.n, 3))
        grads_t = np.zeros((self.n, 3)) if tau is not None else None
        if not hasattr(self, "cross_cp"):
            self.cross_cp = cp.asarray(self.cross)
        for i in range(self.n):
            v = cp.einsum("ab,kbxyz->kaxyz", cp.asarray(R[i]), self.cross_cp)
            dW = cp.einsum("jxyz,kjxyz->kxyz", cp.asarray(G[i]), v)
            dFall = cp.fft.fftshift(cp.fft.fftn(dW * self.sph_cp[None], axes=(1, 2, 3)), axes=(1, 2, 3))
            del v, dW
            F = cp.fft.fftshift(cp.fft.fftn(cp.asarray(state["P"][i], dtype=cp.float64) * self.sph_cp))
            if tau is not None:                   # G_i = F_i phi_i, dG_i/dw = phi_i dF_i/dw
                ph = self.phase(tau[i:i + 1])[0]
                F = F * ph
                dFall = dFall * ph[None]
            w = cp.asarray(state["M"][i], dtype=cp.float64)
            if not self.weighted:
                w = (w >= 0.5).astype(cp.float64)
            dw = self._mask_weight_grad(R[i]) if self.weighted else None
            for k in range(3):
                dF = dFall[k]
                dS = w * dF
                dP = w * 2 * cp.real(cp.conj(F) * dF)
                dM = cp.zeros_like(ms)
                if dw is not None:
                    dS = dS + F * dw[k]
                    dP = dP + (cp.abs(F) ** 2) * dw[k]
                    dM = dw[k]
                d_a2 = 2 * cp.real(cp.conj(sv) * dS)
                dA_vox = d_a2 / msd - a2 * dM / msd ** 2
                dB_vox = (dP - dA_vox) / m1 - num_b * dM / m1 ** 2
                if not self.default:
                    dTM = dA_vox                  # d(|T|^2 / M), the term the noise numerator subtracts
                    if self.weights != "current":
                        dPw = 2 * w * dw[k] if dw is not None else cp.zeros_like(ms)      # dP = 2 m_i dm_i
                        dden = dM * (1.0 + P2d / msd ** 2) - dPw / msd                      # d(M - P/M)
                        dB_vox = (dP - dTM) / den - num_b * dden / den ** 2
                        if self.weights == "both":
                            dA_vox = d_a2 / P2d - a2 * dPw / P2d ** 2                       # d(|T|^2 / P)
                    if dgam is not None:          # d(gamma a) = gamma da + gamma'(M) a dM; the same for b
                        dA_vox = gam * dA_vox + dgam * a_vox * dM
                        dB_vox = gam * dB_vox + dgam * b_vox * dM
                if idx.size == 0:                 # no valid voxel (the smooth gate with N <= 2)
                    continue
                dA = cp.asnumpy(cp.bincount(idx, weights=dA_vox[ok], minlength=S.n_shells))
                dB = cp.asnumpy(cp.bincount(idx, weights=dB_vox[ok], minlength=S.n_shells))
                dz = fac * (dA - eta * dB) / B
                grads[i, k] = dz[lo:hi].sum()
            if tau is not None and idx.size:      # dJ/dtau_i: dG = -(2 pi i xi_a / D) G; dP = 0, dM = 0
                im = cp.imag(cp.conj(sv) * F) * w
                for a in range(3):
                    d_a2 = (4 * math.pi / self.D) * self.xi[a] * im
                    dA_vox = d_a2 / msd
                    dB_vox = -dA_vox / m1
                    if not self.default:
                        if self.weights != "current":
                            dB_vox = -dA_vox / den
                            if self.weights == "both":
                                dA_vox = d_a2 / P2d
                        if self.gate != "hard":   # d(gamma a) = gamma da (dM = 0)
                            dA_vox = gam * dA_vox
                            dB_vox = gam * dB_vox
                    dA = cp.asnumpy(cp.bincount(idx, weights=dA_vox[ok], minlength=S.n_shells))
                    dB = cp.asnumpy(cp.bincount(idx, weights=dB_vox[ok], minlength=S.n_shells))
                    grads_t[i, a] = (fac * (dA - eta * dB) / B)[lo:hi].sum()
        return grads if tau is None else (grads, grads_t)


# ---------------------------------------------------------------------------
def adam_step(s, r, g, prev, alpha, t, v):
    """One trial step: transport the first moment, update the moments, form the step and, optionally, remove its
    mean (project_step). Returns (step, sT, rT, common), common = |mean step| before any projection (radians)."""
    import cupy as cp
    from sfsc_refine.optimise.transport import so3_parallel_transport
    # so3_parallel_transport(eta, xi) = exp(eta/2) xi; the "fixed" variant passes -prev, i.e. transports by exp(-eta/2)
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
        step = step - step.mean(0)
    return step, sT, rT, common


def adam_step_t(s, r, g, alpha, t):
    """One trial shift step: Adam on R^3 per particle, no transport (the reference frame is fixed),
    the mean step removed (the exact gauge of a common shift). Returns (step, sT, rT, common), common = |mean step| before
    the projection (voxels)."""
    sT = RHO1 * s + (1 - RHO1) * g
    rT = RHO2 * r + (1 - RHO2) * g ** 2
    step = alpha * (sT / (1 - RHO1 ** t)) / (np.sqrt(rT / (1 - RHO2 ** t)) + EPS)
    common = float(np.linalg.norm(step.mean(0)))
    return step - step.mean(0), sT, rT, common


def run(P, mask, R_start, outdir, maxIter=100, maxRejectStreak=20, mask_kind=MASK_KIND,
        log=print, variant=None, tau_start=None, alpha_t0=ALPHA_T0, return_tau=False, ckpt=None, ckpt_every=5):
    """Returns (R, val_list, max_val_list, accepted), and the shifts tau as a fifth value with return_tau=True.
    Writes algorithm_logs.json to outdir: one entry per accepted step (iteration, valueSFSC, MaxSFSCValue, RList, the mean step
    in degrees, the mean rotation angle and mean gradient norm, the gauge diagnostics, and with shifts TList and the shift step).
    variant: switches over VARIANT. ckpt: a checkpoint file (module docstring)."""
    import cupy as cp
    from sfsc_refine.optimise.so3 import so3_exp_map
    v = dict(VARIANT, **(variant or {}))
    assert set(v) == set(VARIANT), v
    t0 = time.time()
    obj = Objective(P, mask, mask_kind, weights=v["weights"], gate=v["gate"])
    log(f"[ga] objective prepared in {time.time() - t0:.0f}s (arm {ARM}, mask {mask_kind}, "
        f"shells {SHELLS[0]}-{SHELLS[1] - 1}, alpha0 {ALPHA0:.4f}; variant {v})")
    from sfsc_refine.optimise import checkpoint as ckpt_mod
    R = np.asarray(R_start, dtype=np.float64).copy()
    n = len(R)
    trans = bool(v["translation"])
    tau = (np.zeros((n, 3)) if tau_start is None else np.asarray(tau_start, dtype=np.float64).copy()) if trans else None
    s = np.zeros((n, 3)); r = np.zeros((n, 1) if v["second_moment"] == "scalar" else (n, 3)); prev = np.zeros((n, 3))
    alpha, halvings, streak, k, t = ALPHA0, 0, 0, 0, 1
    st_, rt_, alpha_t = (np.zeros((n, 3)), np.zeros((n, 3)), alpha_t0) if trans else (None, None, None)
    logs = {}
    val_list = max_val_list = None
    fp = f"sfsc_ga_trans|n{n}|shells{SHELLS[0]}-{SHELLS[1]}|{sorted(v.items())}|at{alpha_t0}|{mask_kind}"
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
        log(f"[ga] resumed from the checkpoint: {k} accepted steps, {len(val_list)} evaluations")
    if c is not None and int(c.get("done", 0)):        # the run had finished: return its result
        log("[ga] the checkpoint is of a finished run: returned as saved")
        return (R, val_list, max_val_list, k, tau) if return_tau else (R, val_list, max_val_list, k)
    val, state = obj.evaluate(R, tau=tau)
    if val_list is None:
        val_list, max_val_list = [val], [val]

    def grad(R, state):
        out = obj.gradient(R, state, tau)
        return out if trans else (out, None)
    g, gt = grad(R, state)
    gauge = float(np.linalg.norm(g.sum(0)) / np.linalg.norm(g, axis=1).sum())      # gauge share, before the projection
    g -= g.mean(0)
    if trans:
        gauge_t = float(np.linalg.norm(gt.sum(0)) / max(np.linalg.norm(gt, axis=1).sum(), 1e-300))
        gt -= gt.mean(0)
    while k < maxIter:
        step, sT, rT, common = adam_step(s, r, g, prev, alpha, t, v)
        Rn = R @ cp.asnumpy(so3_exp_map(cp.asarray(step)))
        taun = None
        if trans:
            dtau, stT, rtT, common_t = adam_step_t(st_, rt_, gt, alpha_t, t)
            taun = tau + dtau
        vn, sn = obj.evaluate(Rn, tau=taun)
        val_list.append(vn)
        if vn > max_val_list[-1]:
            k += 1; t += 1; streak = 0
            R, state, s, r, prev = Rn, sn, sT, rT, step
            if trans:
                tau, st_, rt_ = taun, stT, rtT
            if alpha < ALPHA0:
                alpha, halvings = ALPHA0, 0
                if trans:
                    alpha_t = alpha_t0
            max_val_list.append(vn)
            z = sn["zeta"]
            logs[k] = dict(iteration=k, valueSFSC=vn, MaxSFSCValue=vn, RList=R.tolist(),
                           mean_step_deg=float(np.degrees(np.linalg.norm(step, axis=1)).mean()),
                           # summary fields of the log: mean rotation angle and mean gradient norm
                           mean_rotation_angle_deg=float(oc.angle_deg(R).mean()),
                           mean_grad_rot=float(np.linalg.norm(g, axis=1).mean()),
                           # diagnostics: gauge share of the raw gradient this step used; common part of the step
                           # before / after projection (deg); J over the objective's shells and over the rest of 1-45
                           gauge_grad=gauge, step_common_deg=math.degrees(common),
                           step_common_after_deg=math.degrees(float(np.linalg.norm(step.mean(0)))),
                           J_1_K=float(z[SHELLS[0]:SHELLS[1]].sum()), J_K1_45=float(z[SHELLS[1]:46].sum()))
            if trans:                             # the shifts, their step and the gauge diagnostics
                logs[k].update(TList=tau.tolist(), mean_shift_step_vox=float(np.linalg.norm(dtau, axis=1).mean()),
                               shift_step_common_vox=common_t, gauge_grad_t=gauge_t, alpha_t=alpha_t)
            with open(os.path.join(outdir, "algorithm_logs.json"), "w") as f:
                json.dump(logs, f)
            if ckpt and k % ckpt_every == 0:
                ckpt_mod.save(ckpt, fp, R=R, tau=tau, s=s, r=r, prev=prev, st=st_, rt=rt_, alpha=alpha, alpha_t=alpha_t,
                              halvings=halvings, streak=streak, k=k, t=t, val_list=list(val_list), max_val_list=list(max_val_list))
            g, gt = grad(R, state)
            gauge = float(np.linalg.norm(g.sum(0)) / np.linalg.norm(g, axis=1).sum())
            g -= g.mean(0)
            if trans:
                gauge_t = float(np.linalg.norm(gt.sum(0)) / max(np.linalg.norm(gt, axis=1).sum(), 1e-300))
                gt -= gt.mean(0)
            log(f"[ga] accepted {k}: SFSC {vn:.5f}, mean step "
                f"{logs[k]['mean_step_deg']:.4f} deg" + (f", mean shift step {logs[k]['mean_shift_step_vox']:.4f} vox" if trans else "")
                + f" [{time.time() - t0:.0f}s]")
        else:
            max_val_list.append(max_val_list[-1])
            streak += 1
            alpha *= 0.5; halvings += 1
            if trans:
                alpha_t *= 0.5
            if halvings >= N_HALVINGS or streak >= maxRejectStreak:
                log(f"[ga] stop: {halvings} halvings without improvement")
                break
    if ckpt:                                           # the finished state, marked done
        ckpt_mod.save(ckpt, fp, R=R, tau=tau, s=s, r=r, prev=prev, st=st_, rt=rt_, alpha=alpha, alpha_t=alpha_t, halvings=halvings,
                      streak=streak, k=k, t=t, val_list=list(val_list), max_val_list=list(max_val_list), done=1)
    if return_tau:
        return R, val_list, max_val_list, k, tau
    return R, val_list, max_val_list, k
