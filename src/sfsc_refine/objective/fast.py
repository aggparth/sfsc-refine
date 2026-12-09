#!/usr/bin/env python3
"""SFSC objective with its exact analytic gradient, and the Riemannian Adam optimiser that maximises it, on the GPU (cupy).

The objective is the SFSC defined in `objective.shell_sfsc` (sum over shells of zeta_r = eta_r / (2 + eta_r)), evaluated on
particles rotated by `geometry.interp_rotation.Rotator` and, optionally, shifted. The module provides:
  Objective             evaluation of J and its gradient with respect to the rotations (and shifts) of all particles
  adam_step, adam_step_t, gauge_project   the update rules
  run                   the optimisation loop (acceptance rule, step halving, checkpoints, logs)

Objective
  * particles rotated by `os2o3` (2x Fourier oversampling + cubic), with the soft sphere applied before and after rotation;
  * wedge masks from `geometry.wedge_masks` (MASK_KIND), used as weights if soft;
  * SFSC summed over shells SHELLS = (1, 46) by default, i.e. shells 1-45 (shell 0, the DC voxel, is excluded); `passes` sets the
    upper end to K + 1.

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
accepted only if J improves, otherwise the step size is halved; after an acceptance the step size is restored (step_rule). The run
stops when the step has been halved N_HALVINGS = 11 times (0.87 halved 11 times is below 0.0005), after maxRejectStreak
consecutive rejections, or after maxIter accepted steps. The initial step size is ALPHA0 = 0.87 / 25: the step of the earlier
Riemannian Adam implementation divides its Adam step by the number of shells it covers, 25 in its first iteration, so both start
with the same step.

Switches. VARIANT holds the defaults; `run(variant=...)` overrides any subset (`optimise.passes` uses trans_align.BUGS plus
translation=True):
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
  grad_fields    "stored": the three gradient fields of every source, prepared once and rotated at each gradient (about 3x the
                 particles' spline memory, plus an (n, 3, D, D, D) array per gradient) | "rotated": the same derivative from the
                 rotated particle itself. With v(o) = u(R o) and the right perturbation R exp(w), d v / d w_k = sum_j (d_j u)(R o)
                 [R (e_k x o)]_j = grad v(o) . (e_k x o), because (d_j u)(R o) = sum_a R_ja d_a v(o) and R^T R = I. grad v is a
                 spectral derivative on the GPU; nothing is stored. It is the derivative of the band-limited rotated volume, not
                 of the spline interpolant, so it differs slightly from "stored".
  transform      the function g of each shell's eta that is summed: "sfsc" eta / (2 + eta) | "linear" eta |
                 "log" log(1 + eta). The gradient's shell factor is g'(eta): 2 / (2 + eta)^2 | 1 | 1 / (1 + eta).
  step_rule      "reset": after an accepted step the step size returns to its start value | "grow": it doubles, up to the start
                 value, and the halving count falls by one.
  stop_rel       None | a number: stop when the last 10 accepted steps raised J by less than stop_rel x |J| in all.
Diagnostics in every accepted step's log: the gauge share of the raw gradient |sum g| / sum |g|, the common part of the step
before projection, and J over shells 1-K and K+1-45 separately.

Further arguments of `Objective` and `run` (not VARIANT switches):
  sym            None | a point-group object (attributes name, ops, order, exact, free_rot, free_shift): every particle enters
                 once per group element g with pose R_i g and shift g^T tau_i. Two implementations: "sums" (groups whose
                 operations are signed permutations, on an odd box): the three per-voxel sums are replaced by their group sums
                 X(xi) -> sum_g phi_g(xi) X(g xi), phi_g(xi) = exp(2 pi i (g xi - xi) . c / D) for the complex sum (c = D // 2,
                 the rotation centre; 1 for the real sums), at about 1x cost; the gradient is then |G| times the per-particle
                 gradient with the symmetrised sums. "copies" (any group): the sums and the gradient loop over g; dJ/dw_i = sum_g
                 g dJ/dw_i^(g), the same for the shifts. Gauge: only the directions of sym.free_rot / free_shift are projected out
                 (trivial group: all; Cn: the axis; Dn, T, O: none). sym None or order 1 leaves every number and the checkpoint
                 fingerprint as without symmetry.
  sym_noise      "copies" (every copy is a separate sample) | "particles": |T|^2 is replaced by |T|^2 - sum_i |u_i|^2 + D2, with
                 u_i the particle's masked, phased transforms summed over its copies and D2 = sum w^2 |F|^2 over all copies, which
                 removes the cross terms between copies of the same particle.
  soft           None | dict(L, s_deg, blur, beta, ...): soft poses. Each particle enters at L poses R_i E_l (E_0 = I, then
                 rotations by +-s_deg about each array axis) with likelihood weights p_il (`Objective.soft_estep`), computed by
                 the "copies" code with each copy's mask multiplied by p_il; the gauge is that of the trivial group. The weights
                 are re-estimated before the first evaluation and after every accepted step; J and the gradient are then
                 recomputed at the new weights and that J becomes the acceptance baseline (J is not monotone across these
                 E-steps). The logs hold the mean max weight.
                 blur: fixed pose weights exp(-angle^2 / (2 blur^2)) (None: all equal);
                 beta: exponent of the likelihood (0: no E-step, the blur weights only; "auto": the largest beta in [1e-6, 1] for
                 which the mean max weight of a signal-free reference (random signs on the particles) is at most beta_target, 0.25
                 by default, calibrated at the first E-step).
  prior          None | dict(s_r_deg, s_t_vox, lam, R_anchor, tau_anchor): the run maximises J - P with
                 P = (lam / 2n) sum_i (|log(R_a,i^T R_i)|^2 / s_r^2 + |tau_i - tau_a,i|^2 / s_t^2) (rotation angle in radians);
                 gradient -(lam / n) theta_i / s_r^2 and -(lam / n)(tau_i - tau_a,i) / s_t^2, theta_i = log(R_a,i^T R_i) (for the
                 right perturbation R exp(w), d|theta|^2 / dw = 2 J_r^-1(theta)^T theta = 2 theta). The values in val_list are
                 J - P; the logs hold J and P apart. s_r_deg None: shifts only.
  shift_ctl      None | dict with any of: shells (the shift gradient over shells 1..shells only; rotations and J keep shells
                 1..K), freeze_after (no shift step after that many accepted steps), rmax (every trial |tau_i - tau_start,i|
                 clamped to rmax voxels).
  ckpt           a checkpoint file (`optimise.checkpoint`); every ckpt_every accepted steps the whole state is saved (poses,
                 shifts, both Adams' moments, step sizes, counters, the J histories), and a run started with an existing
                 checkpoint of the same fingerprint (particles, shells, switches) continues from it; the gradient is recomputed at
                 the saved poses.

Was: sfsc_fast.py.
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
               translation=False, grad_fields="stored", transform="sfsc", step_rule="reset", stop_rel=None)
TRANSFORMS = ("sfsc", "linear", "log")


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
    def __init__(self, P, mask, mask_kind=MASK_KIND, njobs=32, gradient_fields=True, weights=None, gate=None,
                 grad_fields=None, transform=None, sphere_width=None, sym=None, sym_noise="copies", soft=None):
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
        self.grad_fields = VARIANT["grad_fields"] if grad_fields is None else grad_fields
        self.transform = VARIANT["transform"] if transform is None else transform
        assert self.weights in ("current", "noise", "both") and self.gate in ("hard", "smooth")
        assert self.grad_fields in ("stored", "rotated") and self.transform in TRANSFORMS
        # With 0/1 weights M is an integer and the smooth gate would drop the M = 2 voxels; weights "noise" and "both" equal
        # "current" for 0/1 weights. Both options are for the soft mask only.
        assert self.weighted or (self.weights == "current" and self.gate == "hard")
        self.default = self.weights == "current" and self.gate == "hard"
        self.file_mask = mask
        # sphere_width: the raised-cosine edge in voxels (None: the default of shell_sfsc.soft_sphere, 4). A Fourier-cropped box
        # D' passes 4 D'/D, which is the same physical sphere.
        self.sph = oc.soft_sphere(D, SPHERE_FRAC) if sphere_width is None else oc.soft_sphere(D, SPHERE_FRAC, width_vox=float(sphere_width))
        self.sph_cp = cp.asarray(self.sph)
        self.rot = ir.Rotator(P, ARM, pre_sphere=self.sph, njobs=njobs)
        # The three gradient components of every source, prepared once (about
        # 3x the particles' own memory).  Not needed to evaluate only.
        self.gcoef = None
        if gradient_fields and self.grad_fields == "stored":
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
        kf = cp.fft.fftfreq(D) * 2 * math.pi      # for the spectral derivative of a rotated particle (grad_fields "rotated")
        self.ik = [1j * kf.reshape([D if a == ax else 1 for a in range(3)]) for ax in range(3)]
        # point-group symmetry (module docstring, "sym")
        self.sym = sym if (sym is not None and sym.order > 1) else None
        # sym_noise: "copies" every copy is a separate sample; "particles" |T|^2 -> |T|^2 - sum_i |u_i|^2 + D2 (module docstring)
        assert sym_noise in ("copies", "particles"), sym_noise
        self.sym_noise = sym_noise if self.sym is not None else "copies"
        # soft poses: each particle enters at L poses R_i E_l (E_0 = I, then +-s_deg about each array axis) with weights p_il
        # (likelihood weights, soft_estep); computed by the "copies" code with the copies' masks multiplied by p_il. The gauge is
        # that of the trivial group (a common rotation is free): all three directions are free.
        self.soft = None
        if soft is not None:
            assert self.sym is None and self.weighted and self.weights == "current", "soft poses: no point group, soft masks, current weights"
            from types import SimpleNamespace
            from scipy.spatial.transform import Rotation as _Rot
            a = math.radians(float(soft.get("s_deg", 1.0)))
            ops = [np.eye(3)] + [_Rot.from_rotvec(sg * a * e).as_matrix() for e in np.eye(3) for sg in (1.0, -1.0)]
            ops = ops[:int(soft.get("L", 7))]
            self.sym = SimpleNamespace(name=f"soft{len(ops)}", ops=ops, order=len(ops), exact=False, free_rot=np.eye(3), free_shift=np.eye(3))
            self.sym_mode = "copies"
            self.soft = dict(soft)
            # fixed pose blur g_l = exp(-angle_l^2 / (2 blur^2)) and tempered likelihood exponent beta ("auto": calibrated on a
            # signal-free reference at the first E-step). blur None means g = 1; beta 1 is the untempered likelihood.
            ang = np.array([0.0] + [math.degrees(a)] * (len(ops) - 1))
            bl = soft.get("blur")
            self.soft_g = np.ones(len(ops)) if bl is None else np.exp(-ang ** 2 / (2.0 * float(bl) ** 2))
            b_ = soft.get("beta", 1.0)
            self.soft_beta = None if b_ == "auto" else float(b_)
            self.soft_dynamic = b_ == "auto" or float(b_) != 0.0
            self.soft_calib = None
            self.soft_p = np.tile(self.soft_g / self.soft_g.sum(), (self.n, 1))
            self.default = False
        self.sym_mode = None
        if self.sym is not None:
            self.sym_mode = "sums" if (self.sym.exact and D % 2 == 1) else "copies"
            if self.sym_mode == "sums":
                c = D // 2
                xi_i = cp.rint(self.xi).astype(cp.int64)
                self.sym_idx, self.sym_phase = [], []
                for gop in self.sym.ops:
                    gx = cp.einsum("ab,bxyz->axyz", cp.asarray(np.rint(gop).astype(np.int64)), xi_i)
                    self.sym_idx.append((((gx[0] + c) * D + (gx[1] + c)) * D + (gx[2] + c)).ravel())
                    self.sym_phase.append(cp.exp((2j * math.pi * c / D) * (gx - xi_i).sum(0).astype(cp.float64)))

    def symmetrise(self, X, complex_=False):
        """sum_g phi_g X(g xi) on the fftshifted grid ("sums" mode); phi_g only for the complex sum."""
        cp = self.cp
        flat = X.ravel()
        out = cp.zeros(X.shape, dtype=X.dtype)
        for idx, ph in zip(self.sym_idx, self.sym_phase):
            v = flat[idx].reshape(X.shape)
            out += v * ph if complex_ else v
        return out

    def _sym_res(self, res):
        return dict(sum_v=self.symmetrise(res["sum_v"], True), prod_sum_v=self.symmetrise(res["prod_sum_v"]),
                    mask_sum=self.symmetrise(res["mask_sum"]))

    def _self_terms(self, Prot, M, tau, U, D2, sym_each):
        """sym_noise "particles": per particle y_i = w_i F_i phi_i (the masked, phased transform as the
        sums use it); U[i] += y_i (copies: summed over the copies) or U[i] = Sym(y_i) (sym_each, "sums" mode); D2 += w_i^2 |F_i|^2."""
        cp = self.cp
        sph = self.sph_cp
        for s in range(0, len(Prot), self.S.bs):
            p = cp.asarray(Prot[s:s + self.S.bs], dtype=cp.float64) * sph[None]
            m = cp.asarray(M[s:s + self.S.bs])
            v = cp.fft.fftshift(cp.fft.fftn(p, axes=(-3, -2, -1)), axes=(-3, -2, -1))
            if tau is not None:
                v = v * self.phase(np.asarray(tau)[s:s + self.S.bs])
            w = m.astype(cp.float64) if self.weighted else (m >= 0.5).astype(cp.float64)
            y = v * w
            D2 += cp.sum((w ** 2) * cp.abs(v) ** 2, axis=0)
            for j in range(len(y)):
                if sym_each:
                    U[s + j] = self.symmetrise(y[j], True)
                else:
                    U[s + j] += y[j]
            del p, m, v, w, y

    def soft_estep(self, R, tau, state):
        """Soft poses: the likelihood weights p_il = softmax_l(l_il), l_il = -1/2 sum over the valid voxels of shells SHELLS of
        |y_il - w_il mu_-i|^2 / b_s, mu_-i = (T - U_i) / M (T, U_i, M with the current weights), b_s = the objective's noise term
        averaged over shell s (B_s / its valid voxels). Updates self.soft_p; returns the mean over particles of max_l p_il."""
        cp = self.cp
        ops, L, D = self.sym.ops, self.sym.order, self.D
        if not self.soft_dynamic:                       # beta 0: the fixed blur only (no E-step)
            self.soft_p = np.tile(self.soft_g / self.soft_g.sum(), (self.n, 1))
            return float(self.soft_p.max(1).mean())
        calib = self.soft_beta is None                  # beta "auto", not yet calibrated: also the null reference's log-likelihood
        sph = self.sph_cp
        U = cp.zeros((self.n,) + (D,) * 3, dtype=cp.complex128)
        Msum = cp.zeros((D,) * 3, dtype=cp.float64)

        def batches(j):
            Rg = np.einsum("nab,bc->nac", R, ops[j])
            Pg, Mg = self.rot.rotate_all(Rg), self.masks(Rg)
            tg = None if tau is None else np.asarray(tau) @ ops[j]
            for s0 in range(0, self.n, self.S.bs):
                p = cp.asarray(Pg[s0:s0 + self.S.bs], dtype=cp.float64) * sph[None]
                v = cp.fft.fftshift(cp.fft.fftn(p, axes=(-3, -2, -1)), axes=(-3, -2, -1))
                if tg is not None:
                    v = v * self.phase(tg[s0:s0 + self.S.bs])
                w = cp.asarray(Mg[s0:s0 + self.S.bs]).astype(cp.float64)
                yield s0, v * w, w
        for j in range(L):
            for s0, y, w in batches(j):
                pj = cp.asarray(self.soft_p[s0:s0 + len(y), j])[:, None, None, None]
                U[s0:s0 + len(y)] += pj * y
                Msum += cp.sum(pj * w, axis=0)
        T = U.sum(0)
        sh = state["sh"]
        ok = sh["ok"]
        sidx = self.S.shell_idx
        cnt = np.bincount(cp.asnumpy(sidx[ok]), minlength=self.S.n_shells).astype(np.float64)
        bs = np.where(cnt > 0, np.asarray(sh["B"]) / np.maximum(cnt, 1), np.inf)
        keep = np.zeros(self.S.n_shells, dtype=bool)
        keep[SHELLS[0]:SHELLS[1]] = True
        inv = cp.asarray(np.where(keep & np.isfinite(bs) & (bs > 0), 1.0 / np.where(bs > 0, bs, 1.0), 0.0))
        wv = cp.where(ok & (sidx >= 0), inv[cp.clip(sidx, 0, None)], 0.0)
        Md = cp.maximum(Msum, 1e-12)
        ll = np.zeros((self.n, L))
        if calib:                                       # the signal-free reference: fixed random signs e_k on the particles
            e = np.random.default_rng(int(self.soft.get("seed", 0))).choice([-1.0, 1.0], self.n)
            T0 = cp.zeros_like(T)
            for i in range(self.n):
                T0 += float(e[i]) * U[i]
            ll0 = np.zeros((self.n, L))
        for j in range(L):
            for s0, y, w in batches(j):
                for k in range(len(y)):
                    mu = (T - U[s0 + k]) / Md
                    # the full Gaussian log-likelihood -1/2 sum |y - w mu|^2 / b (the cross term Re(conj(mu) y) / b alone favours
                    # copies by their mask coverage)
                    ll[s0 + k, j] = -0.5 * float(cp.sum(wv * cp.abs(y[k] - w[k] * mu) ** 2))
                    if calib:
                        mu0 = (T0 - float(e[s0 + k]) * U[s0 + k]) / Md
                        ll0[s0 + k, j] = -0.5 * float(cp.sum(wv * cp.abs(y[k] - w[k] * mu0) ** 2))
        lg = np.log(self.soft_g)

        def weights(a, beta):
            z = lg[None] + beta * (a - a.max(1, keepdims=True))
            z -= z.max(1, keepdims=True)
            q = np.exp(z)
            return q / q.sum(1, keepdims=True)
        if calib:                                       # the largest beta in [1e-6, 1] with mean max null weight <= beta_target
            tgt = float(self.soft.get("beta_target", 0.25))
            mmax = lambda b: float(weights(ll0, b).max(1).mean())
            if mmax(1.0) <= tgt:
                beta = 1.0
            else:
                lo, hi = math.log(1e-6), 0.0
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if mmax(math.exp(mid)) <= tgt else (lo, mid)
                beta = math.exp(lo)
            self.soft_beta = beta
            self.soft_calib = dict(beta=beta, beta_target=tgt, null_mean_max_weight=mmax(beta), null_mean_max_weight_beta1=mmax(1.0),
                                   data_mean_max_weight_beta1=float(weights(ll, 1.0).max(1).mean()))
            del T0
        self.soft_p = weights(ll, self.soft_beta)
        del U
        cp.get_default_memory_pool().free_all_blocks()
        return float(self.soft_p.max(1).mean())

    def _t2(self, sv, U, D2):
        cp = self.cp
        Q = cp.zeros(sv.shape, dtype=cp.float64)
        for i in range(len(U)):
            Q += cp.abs(U[i]) ** 2
        return cp.abs(sv) ** 2 - Q + D2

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
        U = D2 = None
        if self.sym_noise == "particles":         # per-particle sums for the noise term
            U = self.cp.zeros((self.n,) + (self.D,) * 3, dtype=self.cp.complex128)
            D2 = self.cp.zeros((self.D,) * 3, dtype=self.cp.float64)
        if self.sym_mode == "copies":             # every particle once per g, pose R_i g, shift g^T tau_i
            res, P2 = None, None
            for j, gop in enumerate(self.sym.ops):
                Rg = np.einsum("nab,bc->nac", R, gop)
                Pg, Mg = self.rot.rotate_all(Rg), self.masks(Rg)
                if self.soft is not None:                 # soft poses: copy j weighted by p_ij
                    Mg = Mg * self.soft_p[:, j].astype(Mg.dtype)[:, None, None, None]
                rg = (self.S.sums(Pg, Mg, self.sph, weighted=self.weighted) if tau is None
                      else self.sums_shift(Pg, Mg, np.asarray(tau) @ gop))
                res = rg if res is None else {k: res[k] + rg[k] for k in res}
                if U is not None:
                    self._self_terms(Pg, Mg, None if tau is None else np.asarray(tau) @ gop, U, D2, False)
                if self.weights != "current":
                    P2 = self.sum_sq(Mg) if P2 is None else P2 + self.sum_sq(Mg)
                if j == 0:
                    Prot, M = Pg, Mg
                else:
                    del Pg, Mg
        else:
            Prot = self.rot.rotate_all(R)
            M = self.masks(R)
            res = self.S.sums(Prot, M, self.sph, weighted=self.weighted) if tau is None else self.sums_shift(Prot, M, tau)
            P2 = None if self.weights == "current" else self.sum_sq(M)
            if self.sym_mode == "sums":
                if U is not None:
                    self._self_terms(Prot, M, tau, U, D2, True)
                    D2 = self.symmetrise(D2)
                res = self._sym_res(res)
                P2 = None if P2 is None else self.symmetrise(P2)
        if U is not None:
            res["T2"] = self._t2(res["sum_v"], U, D2)
        sh = self.S.shells(res) if self.default and ok_fixed is None and U is None else self.shells(res, P2, ok_fixed)
        z = sh["zeta"]
        val = z if self.transform == "sfsc" else g_of(np.asarray(sh["eta"], dtype=np.float64), self.transform)
        return float(val[SHELLS[0]:SHELLS[1]].sum()), dict(P=Prot, M=M, res=res, zeta=z, P2=P2, sh=sh, U=U)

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
        t2 = res["T2"] if "T2" in res else cp.abs(sv) ** 2      # |T|^2 (sym_noise "particles": corrected)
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
        """The rotation gradient (n, 3); with tau also the shift gradient: returns (g_rot, g_tau).
        With a symmetry: "sums" |G| x the per-particle gradient with the symmetrised sums (the per-voxel factors are invariant
        under the group, so sum_g of the copies' terms is |G| times one of them); "copies" the sum over g of g times the
        gradient of copy g (pose R_i g, shift g^T tau_i), because R exp(w) g = R g exp(g^T w)."""
        if self.sym_mode is None:
            return self._gradient(R, state, tau)
        if self.sym_mode == "sums":
            out = self._gradient(R, state, tau)
            G = float(self.sym.order)
            return out * G if tau is None else (out[0] * G, out[1] * G)
        gr = np.zeros((self.n, 3))
        gt = np.zeros((self.n, 3)) if tau is not None else None
        for j, gop in enumerate(self.sym.ops):
            Rg = np.einsum("nab,bc->nac", R, gop)
            st = dict(state, P=self.rot.rotate_all(Rg), M=self.masks(Rg))
            if self.soft is not None:                     # soft poses: p fixed within the step; mask derivative scaled alike
                st["M"] = st["M"] * self.soft_p[:, j].astype(st["M"].dtype)[:, None, None, None]
                st["Mscale"] = self.soft_p[:, j]
            out = self._gradient(Rg, st, None if tau is None else np.asarray(tau) @ gop)
            gc, gtc = (out, None) if tau is None else out
            gr += gc @ gop.T
            if tau is not None:
                gt += gtc @ gop.T
            del st
        return gr if tau is None else (gr, gt)

    def _gradient(self, R, state, tau=None):
        """The gradient at poses R (state from `evaluate`), before the combination over symmetry copies done in `gradient`."""
        cp = self.cp
        S, res = self.S, state["res"]
        sv, pr = res["sum_v"], res["prod_sum_v"]
        ms = res["mask_sum"].astype(cp.float64)
        U = state.get("U")                        # per-particle sums, sym_noise "particles"
        ok = (ms >= 2) & (S.shell_idx >= 0) if (self.default and U is None) else state["sh"]["ok"]
        idx = S.shell_idx[ok]
        msd = cp.where(ok, ms, 1.0)
        m1 = cp.where(ok, ms - 1, 1.0)
        a2 = res["T2"] if U is not None else (cp.abs(sv) ** 2)
        num_b = pr - a2 / msd
        z = state["zeta"]
        sh = S.shells(res) if (self.default and U is None) else state["sh"]
        eta, B = sh["eta"], np.where(sh["B"] > 0, sh["B"], np.inf)
        if not self.default:                      # options: denominators and signal term of weights "noise" / "both", smooth gate
            P2d = cp.where(ok, state["P2"], 1.0) if self.weights != "current" else None
            den = m1 if self.weights == "current" else msd - P2d / msd
            a_vox = a2 / P2d if self.weights == "both" else a2 / msd
            b_vox = num_b / den
            gam, dgam = self.gate_of(ms)
            if self.gate == "hard":
                gam = cp.ones_like(ms)
        fac = dg_of(np.asarray(eta, dtype=np.float64), self.transform)
        lo, hi = SHELLS
        stored = self.grad_fields == "stored"
        if stored:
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
            if stored:
                v = cp.einsum("ab,kbxyz->kaxyz", cp.asarray(R[i]), self.cross_cp)
                dW = cp.einsum("jxyz,kjxyz->kxyz", cp.asarray(G[i]), v)
            else:                                 # grad v . (e_k x o), v the rotated particle (module docstring)
                V = cp.fft.fftn(cp.asarray(state["P"][i], dtype=cp.float64))
                v = cp.stack([cp.real(cp.fft.ifftn(V * self.ik[a])) for a in range(3)])
                dW = cp.einsum("axyz,kaxyz->kxyz", v, self.cross_cp)
                del V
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
            if dw is not None and state.get("Mscale") is not None:   # soft poses: copy weight p_ij
                dw = dw * float(state["Mscale"][i])
            svi = sv if U is None else sv - U[i]  # d(|T|^2 - |u_i|^2) = 2 Re(conj(T - u_i) dy_i)
            for k in range(3):
                dF = dFall[k]
                dS = w * dF
                dP = w * 2 * cp.real(cp.conj(F) * dF)
                dM = cp.zeros_like(ms)
                if dw is not None:
                    dS = dS + F * dw[k]
                    dP = dP + (cp.abs(F) ** 2) * dw[k]
                    dM = dw[k]
                d_a2 = 2 * cp.real(cp.conj(svi) * dS)
                if U is not None:                 # d(w^2 |F|^2), the diagonal term D2
                    d_a2 = d_a2 + 2 * (w ** 2) * cp.real(cp.conj(F) * dF)
                    if dw is not None:
                        d_a2 = d_a2 + 2 * w * dw[k] * cp.abs(F) ** 2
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
                im = cp.imag(cp.conj(svi) * F) * w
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
                    grads_t[i, a] = (fac * (dA - eta * dB) / B)[lo:min(hi, getattr(self, "shift_hi", hi))].sum()   # shells 1..K_t
        return grads if tau is None else (grads, grads_t)


# ---------------------------------------------------------------------------
def gauge_project(x, B):
    """Remove the mean of x (rows) along the gauge directions B (3 x k; None: all three directions)."""
    return x - x.mean(0) if B is None else x - (x.mean(0) @ B) @ B.T


def adam_step(s, r, g, prev, alpha, t, v, free=None):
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


def run(P, mask, R_start, outdir, maxIter=100, maxRejectStreak=20, mask_kind=MASK_KIND,
        log=print, variant=None, tau_start=None, alpha_t0=ALPHA_T0, return_tau=False, ckpt=None, ckpt_every=5, sphere_width=None, sym=None, sym_noise="copies", prior=None, shift_ctl=None, soft=None):
    """Returns (R, val_list, max_val_list, accepted), and the shifts tau as a fifth value with return_tau=True.
    Writes algorithm_logs.json to outdir: one entry per accepted step (iteration, valueSFSC, MaxSFSCValue, RList, the mean step
    in degrees, the mean rotation angle and mean gradient norm, the gauge diagnostics, and with shifts TList and the shift step).
    variant: switches over VARIANT; sym, sym_noise, soft, prior, shift_ctl and ckpt are described in the module docstring.
    The shift step is ALPHA_T0 voxels at the start (alpha_t0); sphere_width is the soft sphere's edge in voxels (None: 4)."""
    import cupy as cp
    from sfsc_refine.optimise.so3 import so3_exp_map
    v = dict(VARIANT, **(variant or {}))
    assert set(v) == set(VARIANT), v
    t0 = time.time()
    obj = Objective(P, mask, mask_kind, weights=v["weights"], gate=v["gate"], grad_fields=v["grad_fields"], transform=v["transform"],
                    sphere_width=sphere_width, sym=sym, sym_noise=sym_noise, soft=soft)
    free_r = None if obj.sym is None else obj.sym.free_rot        # the gauge directions left by the symmetry
    free_t = None if obj.sym is None else obj.sym.free_shift
    if obj.sym is not None:
        log(f"[ga] symmetry {obj.sym.name} (order {obj.sym.order}, mode {obj.sym_mode}, noise term {obj.sym_noise}); gauge directions: rotation "
            f"{free_r.shape[1]}, shift {free_t.shape[1]}")
    assert v["step_rule"] in ("reset", "grow")
    log(f"[ga] objective prepared in {time.time() - t0:.0f}s (arm {ARM}, mask {mask_kind}, "
        f"shells {SHELLS[0]}-{SHELLS[1] - 1}, alpha0 {ALPHA0:.4f}; variant {v})")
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
    fp = f"sfsc_fast|n{n}|shells{SHELLS[0]}-{SHELLS[1]}|{sorted(v.items())}|at{alpha_t0}|{mask_kind}|sw{sphere_width}"
    if obj.sym is not None:
        fp += f"|sym{obj.sym.name}" + ("" if obj.sym_noise == "copies" else f"|noise-{obj.sym_noise}")
    if soft is not None:                               # soft poses
        fp += f"|soft{sorted(soft.items())}"
    if shift_ctl:                                      # shift controls: shells, freeze_after, rmax
        if shift_ctl.get("shells") is not None:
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
        log(f"[ga] resumed from the checkpoint: {k} accepted steps, {len(val_list)} evaluations")
    if c is not None and int(c.get("done", 0)):        # the run had finished: return its result
        log("[ga] the checkpoint is of a finished run: returned as saved")
        return (R, val_list, max_val_list, k, tau) if return_tau else (R, val_list, max_val_list, k)
    val, state = obj.evaluate(R, tau=tau)
    if obj.soft is not None:                          # soft poses: the first E-step, then J at those weights
        cf = os.path.join(outdir, "soft_calibration.json")
        if obj.soft_beta is None and os.path.exists(cf):   # a resumed run keeps the beta calibrated at its start
            obj.soft_calib = json.load(open(cf))
            obj.soft_beta = float(obj.soft_calib["beta"])
        pm_ = obj.soft_estep(R, tau, state)
        val, state = obj.evaluate(R, tau=tau)
        log(f"[ga] soft poses: L {obj.sym.order}, s {obj.soft.get('s_deg', 1.0)} deg, blur {obj.soft.get('blur')}, beta {obj.soft_beta} "
            f"(calibration {obj.soft_calib}); first E-step: mean max weight {pm_:.3f}")
        if obj.soft_calib is not None:                # the calibrated beta, kept with the run
            with open(os.path.join(outdir, "soft_calibration.json"), "w") as f:
                json.dump(obj.soft_calib, f, indent=1)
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
    g, gt = grad(R, state)
    gauge = float(np.linalg.norm(g.sum(0)) / np.linalg.norm(g, axis=1).sum())      # gauge share, before the projection
    g = gauge_project(g, free_r)
    if trans:
        gauge_t = float(np.linalg.norm(gt.sum(0)) / max(np.linalg.norm(gt, axis=1).sum(), 1e-300))
        gt = gauge_project(gt, free_t)
    while k < maxIter:
        step, sT, rT, common = adam_step(s, r, g, prev, alpha, t, v, free=free_r)
        Rn = R @ cp.asnumpy(so3_exp_map(cp.asarray(step)))
        taun = None
        if trans:
            dtau, stT, rtT, common_t = adam_step_t(st_, rt_, gt, alpha_t, t, free=free_t)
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
                           # summary fields of the log: mean rotation angle and mean gradient norm
                           mean_rotation_angle_deg=float(oc.angle_deg(R).mean()),
                           mean_grad_rot=float(np.linalg.norm(g, axis=1).mean()),
                           # diagnostics: gauge share of the raw gradient this step used; common part of the step
                           # before / after projection (deg); J over the objective's shells and over the rest of 1-45
                           gauge_grad=gauge, step_common_deg=math.degrees(common),
                           step_common_after_deg=math.degrees(float(np.linalg.norm(step.mean(0)))),
                           J_1_K=float(z[SHELLS[0]:SHELLS[1]].sum()), J_K1_45=float(z[SHELLS[1]:46].sum()))
            if prior is not None:                     # J and the prior apart
                logs[k].update(J=float(Jn), prior_penalty=float(Pn))
            if trans:                             # the shifts, their step and the gauge diagnostics
                logs[k].update(TList=tau.tolist(), mean_shift_step_vox=float(np.linalg.norm(dtau, axis=1).mean()),
                               shift_step_common_vox=common_t, gauge_grad_t=gauge_t, alpha_t=alpha_t)
            with open(os.path.join(outdir, "algorithm_logs.json"), "w") as f:
                json.dump(logs, f)
            if ckpt and k % ckpt_every == 0:
                ckpt_mod.save(ckpt, fp, R=R, tau=tau, s=s, r=r, prev=prev, st=st_, rt=rt_, alpha=alpha, alpha_t=alpha_t,
                              halvings=halvings, streak=streak, k=k, t=t, val_list=list(val_list), max_val_list=list(max_val_list))
            if obj.soft is not None and obj.soft_dynamic:   # E-step; J and gradient at the new weights; J is the baseline
                                                            # (not with beta 0: the weights are fixed)
                pm_ = obj.soft_estep(R, tau, state)
                vb, state = obj.evaluate(R, tau=tau)
                vb = vb - penalty(R, tau)[0]
                val_list.append(vb)
                max_val_list[-1] = vb
                logs[k].update(soft_mean_max_weight=pm_, J_after_estep=float(vb))
            g, gt = grad(R, state)
            gauge = float(np.linalg.norm(g.sum(0)) / np.linalg.norm(g, axis=1).sum())
            g = gauge_project(g, free_r)
            if trans:
                gauge_t = float(np.linalg.norm(gt.sum(0)) / max(np.linalg.norm(gt, axis=1).sum(), 1e-300))
                gt = gauge_project(gt, free_t)
            log(f"[ga] accepted {k}: SFSC {vn:.5f}, mean step "
                f"{logs[k]['mean_step_deg']:.4f} deg" + (f", mean shift step {logs[k]['mean_shift_step_vox']:.4f} vox" if trans else "")
                + f" [{time.time() - t0:.0f}s]")
            if v["stop_rel"] is not None and len(max_val_list) > 1:
                acc = [x for a, x in zip(max_val_list, max_val_list[1:]) if x > a]      # J after each accepted step
                if len(acc) > 10 and acc[-1] - acc[-11] < float(v["stop_rel"]) * abs(acc[-1]):
                    log(f"[ga] stop: the last 10 accepted steps raised J by {acc[-1] - acc[-11]:.3g} (< {v['stop_rel']} x |J|)")
                    break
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
