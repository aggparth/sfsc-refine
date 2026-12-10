#!/usr/bin/env python3
"""GPU evaluation of the SFSC objective and its analytic gradient, with the particles streamed through the GPU.

Maximises J = sum_r g(eta_r) over the shells r 1..K (RunSettings.shells, `objective.settings`, set for each pass by optimise.passes.run_pass; shell 0, the DC voxel, is excluded) with respect to a
rotation R_i and a shift tau_i per particle, by gradient ascent with Adam (adaptive moment estimation) on SO(3) x R^3. Here
eta_r is the per-shell signal-to-noise ratio of `objective.shell_sfsc` and zeta_r = eta_r / (2 + eta_r) the Fourier shell
correlation (FSC) it implies, the shell-wise SFSC; g(eta) = zeta by default.
The module provides `Objective` (value and gradient), `StreamRotator`, the Adam steps (`adam_step`, `adam_step_t`), the gauge
projection (`gauge_project`) and the driver `run`.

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

Objective (per Fourier voxel xi, with the sphered particle u_i rotated by R_i, F_i its transform, w_i the wedge weight)
  rotation   the particle is multiplied by a soft sphere (raised-cosine edge starting at SPHERE_FRAC of D/2), zero-padded in
             Fourier space onto a 2x grid, B-spline prefiltered (order 3, mode mirror) and sampled by affine_transform (order 3,
             prefilter off, mirror); the coefficients are float64, (2D)^3 x 8 bytes per particle. The sphere is applied again to
             the rotated particle before the FFT.
  masks      soft wedge weights from `geometry.wedge_masks` (MASK_KIND "soft"), float32, computed on the GPU at every pose.
  shifts     tau_i (voxels, reference-frame array axes) enters as the phase ramp phi_i(xi) = exp(-2 pi i xi . tau_i / D) on the
             transform of the rotated, sphered particle; xi are the fftshifted integer coordinates, D the box size. Only the
             evaluation with shifts is supported (`evaluate` asserts tau is not None).
  sums       S_v = sum_i w_i F_i, P = sum_i w_i |F_i|^2, M = sum_i w_i (per voxel; `sums_shift`, accumulated in float64).
  per shell  on the voxels with M >= 2: A_r = sum |S_v|^2 / M, B_r = sum (P - |S_v|^2 / M) / (M - 1), eta_r = A_r / B_r,
             zeta_r = eta_r / (2 + eta_r) (the formulas of `objective.shell_sfsc`, with the weights w_i in place of 0/1 masks).
  transform  VARIANT["transform"] selects the function g of eta_r that is summed: "sfsc" eta / (2 + eta) | "linear" eta |
             "log" log(1 + eta). The gradient's shell factor is g'(eta): 2 / (2 + eta)^2 | 1 | 1 / (1 + eta).
  SHELL_W    None, or per-shell weights w_s (length >= the shells' end): J = sum_s w_s g(eta_s) over the shells, and every shell's gradient
             term is multiplied by w_s. SHELL_W is a module setting that nothing in the package sets (always None).
  W_i        RunSettings.weight_volumes: None, or per-particle weight volumes W_i (n, s, s, s) on the full centred grid (index s // 2 is zero frequency) for
             particles that are premultiplied by the contrast transfer function (RELION 5 pseudo-subtomograms). Then
             W~_i(xi) = W_i(c R_i xi) (c = RunSettings.wscale) is sampled by a cubic B-spline (so J is smooth in R; 0 outside W's grid), and a voxel
             counts for particle i when W~_i > weps x max(W_i). The sums become S_v = sum_i F_i, P = sum_i |F_i|^2 / W~_i,
             M = sum_i W~_i and N = number of counted particles; a = |S_v|^2 / M, b = (P - a) / (N - 1) on the voxels with N >= 2
             (`sums_vol`, `shells_vol`). c = s / (s + 1) maps RELION's even box s onto the odd box s + 1 used here (1.0 when
             W is given on this module's own grid). dW~/dw_k is a central difference of the interpolant in the rotation with
             step WDIFF (radians).
  Not supported (the constructor asserts them off): point-group symmetry, soft poses, the per-particle noise term
  (sym_noise "particles"), grad_fields "stored", weights other than "current" and gate other than "hard". The code paths that
  implement them are retained but are not reachable.

Gradient (rotation), with respect to right perturbations R_i -> R_i exp(w), w in R^3 (grad_fields "rotated")
  d F_i / d w_k = FFT(S . grad v . (e_k x o)), where v(o) = u_i(R_i o) is the rotated particle and S the sphere: with
  d v / d w_k = sum_j (d_j u)(R o) [R (e_k x o)]_j = grad v(o) . (e_k x o), because (d_j u)(R o) = sum_a R_ja d_a v(o) and
  R^T R = I. grad v is a spectral derivative on the GPU; nothing is stored. It is the derivative of the band-limited rotated
  volume, not of the spline interpolant. With dA = d(|S_v|^2 / M) and dB = d((P - |S_v|^2 / M) / (M - 1)) per voxel,
  d zeta_r = 2 / (2 + eta_r)^2 (dA_r - eta_r dB_r) / B_r, differentiated in full. The derivative of the soft mask weights is
  included. The sum over voxels uses per-voxel weights fac_s / B_s and fac_s eta_s / B_s of the voxel's shell s (fac = g'(eta)),
  which equals summing per shell first, in a different order. The gradient for the shifts needs no further FFT:
  d F_i / d tau_a = -2 pi i xi_a / D F_i. With weight volumes the weight derivative enters as dP = 2 Re(F_i^* dF_i) / W~_i
  - |F_i|^2 dW~_i / W~_i^2 and dM = dW~_i (N is constant), and the shifts have dP = dM = 0.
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
    gate, weights, grad_fields, translation   gate "hard" (voxels with M >= 2), weights "current", grad_fields "rotated" and
                   translation True are what this module supports; `Objective` asserts the first three.
  prior      None, or dict(s_r_deg, s_t_vox, lam, R_anchor, tau_anchor): the run maximises J - P with
             P = (lam / 2n) sum_i (|log(R_a,i^T R_i)|^2 / s_r^2 + |tau_i - tau_a,i|^2 / s_t^2) (rotation angle in radians);
             gradients -(lam / n) theta_i / s_r^2 and -(lam / n)(tau_i - tau_a,i) / s_t^2 with theta_i = log(R_a,i^T R_i).
  shift_ctl  None, or dict with any of shells (the shift gradient over shells 1..shells only, or "half": shells 1..K // 2 of the
             current K; rotations and J keep shells 1..K), freeze_after (no shift step after that many accepted steps) and rmax
             (every trial |tau_i - tau_start,i| is projected onto a ball of rmax voxels).
  k_update   None or a `k_selection.kratchet.KRatchet` (Dynamic K): at every due accepted step and at every stop it measures K
             at the current poses with RELION and may raise K (Objective.set_shells); the poses are then re-scored and that J becomes the acceptance
             baseline (a rise at a stop cancels the stop).
  ckpt       a checkpoint file (`optimise.checkpoint`); every ckpt_every accepted steps the poses, shifts, both Adams' moments,
             step sizes, counters and J histories are saved, and a run started with an existing checkpoint of the same
             fingerprint (particles, shells, switches) continues from it, recomputing the gradient at the saved poses.
  Each accepted step writes algorithm_logs.json in outdir with J, the poses, the mean step, and the diagnostics: the gauge share
  of the raw gradient |sum g| / sum |g|, the common part of the step before and after projection, and J over shells 1-K and
  over the shells above K (J_above_K) separately.
"""
import json
import math
import os
import time

import numpy as np


from sfsc_refine import config
from sfsc_refine.objective import shell_sfsc as oc
from sfsc_refine.geometry import wedge_masks as mm
from sfsc_refine.objective.settings import RunSettings, guard

ARM = "os2o3"
MASK_KIND = "soft"            # wedge weights in [0, 1] (geometry.wedge_masks)
SPHERE_FRAC = 0.9
# per-particle weight volumes, their scale c and threshold: RunSettings.weight_volumes, wscale, weps (objective.settings)
WDIFF = 1e-4     # rotation step (rad) of the central difference dW~/dw_k
SHELL_W = None   # None, or per-shell weights w_s (length >= the shells' end); J = sum_s w_s g(eta_s) over the shells and every
                 # shell's gradient term is multiplied by w_s (FSC-weighted objective). Nothing in the package sets it.
ALPHA0 = 0.87 / 25
N_HALVINGS = 11
RHO1, RHO2, EPS = 0.91, 0.95, 1e-8
VARIANT = dict(transport="coded", project_step=False, gate="hard", second_moment="component", weights="current",
               translation=False, grad_fields="stored", transform="sfsc", step_rule="reset", stop_rel=None)
TRANSFORMS = ("sfsc", "linear", "log")
STORE = "recompute"           # StreamRotator store: "recompute" or "gpu"
# RunSettings.cache_gb (None: the setting stream_cache_gb): with store "recompute", the coefficients of the first particles
# that fit in cache_gb (GiB) are kept on the GPU after their first use (made once, not at every rotation); 0 = none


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
                 grad_fields=None, transform=None, sphere_width=None, sym=None, sym_noise="copies", soft=None, settings=None):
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
        assert self.grad_fields in ("stored", "rotated") and self.transform in TRANSFORMS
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
            "sfsc_gpu: only the fast path (os2o3, grad_fields rotated, soft masks, current weights, hard gate)"
        assert sym is None and soft is None and sym_noise == "copies", "sfsc_gpu: symmetry and soft poses are not ported"
        cg = self.settings.cache_gb
        self.cache_gb = float(config.get("stream_cache_gb")) if cg is None else float(cg)
        self.rot = StreamRotator(P, self.sph, STORE, cache_gb=self.cache_gb)   # streamed: coefficients per particle (or cached)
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
        self._P = P                                     # kept on the host to rebuild the coefficients (rebuild_gpu)
        self.gbatch = int(self.settings.gbatch)
        # grad_fields "stored" (asserted off above): the gradient fields of every source, prepared once.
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
        kf = cp.fft.fftfreq(D) * 2 * math.pi      # angular frequencies for the spectral derivative of a rotated particle
        self.ik = [1j * kf.reshape([D if a == ax else 1 for a in range(3)]) for ax in range(3)]
        # Point-group symmetry (not supported: the assertion above requires sym None, so this and the code that uses sym_mode are
        # unreachable). sym is a group object with ops (3 x 3 matrices), order, exact, free_rot and free_shift.
        self.sym = sym if (sym is not None and sym.order > 1) else None
        # sym_noise: "copies" treats every symmetry copy as a separate sample; "particles" uses |T|^2 - sum_i |u_i|^2 + D2.
        assert sym_noise in ("copies", "particles"), sym_noise
        self.sym_noise = sym_noise if self.sym is not None else "copies"
        # Soft poses (not supported: the assertion above requires soft None). Each particle enters at L poses R_i E_l (E_0 = I,
        # +-s_deg about each array axis) with weights p_il (likelihood weights, soft_estep), computed by the symmetry-copies code
        # with the copies' masks multiplied by p_il. A common rotation stays free: all three gauge directions.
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
            # Fixed pose blur g and tempered likelihood beta ("auto": calibrated on a signal-free reference at the first E-step).
            # blur None and beta 1 give the plain likelihood weights.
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

    def release_gpu(self):
        """Free the large GPU arrays (the spline coefficients, (2D)^3 per particle, and the memory pool's cached blocks), so that
        another objective can use the GPU; `rebuild_gpu` makes the coefficients again."""
        self.rot.coef = None
        self.rot.cache, self.rot.have = None, None       # the cache too (made again at the next rotation)
        if hasattr(self, "cross_cp"):
            del self.cross_cp
        self.cp.get_default_memory_pool().free_all_blocks()

    def rebuild_gpu(self):
        """Makes the coefficients again (the same particles and sphere, the same deterministic spline filter)."""
        self.rot = StreamRotator(self._P, self.sph, STORE, cache_gb=self.cache_gb)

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
        """For sym_noise "particles": per particle y_i = w_i F_i phi_i (the masked, phased transform as the sums use it);
        U[i] += y_i (copies: summed over the copies) or U[i] = Sym(y_i) (sym_each, "sums" mode); D2 += w_i^2 |F_i|^2."""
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
        """Soft poses: the likelihood weights p_il = softmax_l(l_il), l_il = -1/2 sum over the valid voxels of the objective's shells of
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
        keep[self.shell_range[0]:self.shell_range[1]] = True
        inv = cp.asarray(np.where(keep & np.isfinite(bs) & (bs > 0), 1.0 / np.where(bs > 0, bs, 1.0), 0.0))
        wv = cp.where(ok & (sidx >= 0), inv[cp.clip(sidx, 0, None)], 0.0)
        Md = cp.maximum(Msum, 1e-12)
        ll = np.zeros((self.n, L))
        if calib:                                       # the signal-free reference: fixed random signs e_k
            e = np.random.default_rng(int(self.soft.get("seed", 0))).choice([-1.0, 1.0], self.n)
            T0 = cp.zeros_like(T)
            for i in range(self.n):
                T0 += float(e[i]) * U[i]
            ll0 = np.zeros((self.n, L))
        for j in range(L):
            for s0, y, w in batches(j):
                for k in range(len(y)):
                    mu = (T - U[s0 + k]) / Md
                    # the full Gaussian log-likelihood -1/2 sum |y - w mu|^2 / b (the cross term Re(conj(mu) y) / b alone
                    # favours copies by their mask coverage)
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

    def evaluate(self, R, ok_fixed=None, tau=None):
        """Returns (J, state). ok_fixed: a valid-voxel set to use instead of M >= 2 (to freeze it in a finite difference).
        tau: shifts (n, 3) in voxels, or None (no shifts)."""
        U = D2 = None
        if self.sym_noise == "particles":         # unreachable (sym_noise must be "copies")
            U = self.cp.zeros((self.n,) + (self.D,) * 3, dtype=self.cp.complex128)
            D2 = self.cp.zeros((self.D,) * 3, dtype=self.cp.float64)
        if self.sym_mode == "copies":             # unreachable (no symmetry): per g: pose R_i g, shift g^T tau_i
            res, P2 = None, None
            for j, gop in enumerate(self.sym.ops):
                Rg = np.einsum("nab,bc->nac", R, gop)
                Pg, Mg = self.rot.rotate_all(Rg), self.masks(Rg)
                if self.soft is not None:                 # copy j of particle i weighted by p_ij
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
        else:                                     # streamed: the only reachable path (shifts, current weights, no symmetry)
            assert tau is not None and self.weights == "current" and self.sym_mode is None and U is None, \
                "sfsc_stream: only the GPU fast path (shifts, current weights, no symmetry)"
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
            Prot = M = None
            P2 = None
            if self.sym_mode == "sums":
                if U is not None:
                    self._self_terms(Prot, M, tau, U, D2, True)
                    D2 = self.symmetrise(D2)
                res = self._sym_res(res)
                P2 = None if P2 is None else self.symmetrise(P2)
        if U is not None:
            res["T2"] = self._t2(res["sum_v"], U, D2)
        if self.vol:
            sh = self.shells_vol(res)
        else:
            sh = self.S.shells(res) if self.default and ok_fixed is None and U is None else self.shells(res, P2, ok_fixed)
        z = sh["zeta"]
        val = z if self.transform == "sfsc" else g_of(np.asarray(sh["eta"], dtype=np.float64), self.transform)
        if SHELL_W is not None:                                     # FSC-weighted shells
            val = np.asarray(val, dtype=np.float64) * np.asarray(SHELL_W, dtype=np.float64)[:len(val)]
        return float(val[self.shell_range[0]:self.shell_range[1]].sum()), dict(P=Prot, M=M, res=res, zeta=z, P2=P2, sh=sh, U=U)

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
        t2 = res["T2"] if "T2" in res else cp.abs(sv) ** 2      # T2 with sym_noise "particles"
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
        th = math.radians(self.half_angle)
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

    def _mask_weight_grad_batch(self, Rb):
        """_mask_weight_grad for a batch of poses: (b, 3, D, D, D) on the GPU (the same formula, vectorised over the batch)."""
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
        """The rotation gradient (n, 3); with tau also the shift gradient: returns (g_rot, g_tau).
        With a symmetry (unreachable here): "sums" |G| x the per-particle gradient with the symmetrised sums (the per-voxel
        factors are invariant under the group, so sum_g of the copies' terms is |G| times one of them); "copies" the sum over g
        of g times the gradient of copy g (pose R_i g, shift g^T tau_i), because R exp(w) g = R g exp(g^T w)."""
        if self.sym_mode is None:
            return self._gradient_vol(R, state, tau) if self.vol else self._gradient(R, state, tau)
        if self.sym_mode == "sums":
            out = self._gradient(R, state, tau)
            G = float(self.sym.order)
            return out * G if tau is None else (out[0] * G, out[1] * G)
        gr = np.zeros((self.n, 3))
        gt = np.zeros((self.n, 3)) if tau is not None else None
        for j, gop in enumerate(self.sym.ops):
            Rg = np.einsum("nab,bc->nac", R, gop)
            st = dict(state, P=self.rot.rotate_all(Rg), M=self.masks(Rg))
            if self.soft is not None:                     # p fixed within the step; the mask derivative scaled the same way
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
        """The gradient for soft masks, current weights, hard gate and no symmetry, batched over self.gbatch particles. Each
        particle's voxel terms are summed over voxels with the per-shell factors fac_s / B_s and fac_s eta_s / B_s as per-voxel
        weights (the same sum as summing per shell first and then over shells, in a different order). The batch's particles are
        rotated and masked again at the poses R (they are not stored by `evaluate`)."""
        cp = self.cp
        S, res = self.S, state["res"]
        sv, pr = res["sum_v"], res["prod_sum_v"]
        ms = res["mask_sum"].astype(cp.float64)
        ok = (ms >= 2) & (S.shell_idx >= 0)
        msd = cp.where(ok, ms, 1.0)
        m1 = cp.where(ok, ms - 1, 1.0)
        a2 = cp.abs(sv) ** 2
        num_b = pr - a2 / msd
        sh = S.shells(res)
        eta, B = sh["eta"], np.where(sh["B"] > 0, sh["B"], np.inf)
        fac = dg_of(np.asarray(eta, dtype=np.float64), self.transform)
        lo, hi = self.shell_range
        si = cp.where(S.shell_idx >= 0, S.shell_idx, 0)

        def vox_w(hi_):
            sel = np.zeros(S.n_shells); sel[lo:hi_] = 1.0
            if SHELL_W is not None:                                  # each shell's term times w_s
                sel = sel * np.asarray(SHELL_W, dtype=np.float64)[:S.n_shells]
            wa, wb = cp.asarray(sel * fac / B), cp.asarray(sel * fac * eta / B)
            return cp.where(ok, wa[si], 0.0), cp.where(ok, wb[si], 0.0)
        wA, wB = vox_w(hi)
        wAt, wBt = vox_w(min(hi, ((hi - 1) // 2 + 1) if getattr(self, "shift_half", False)   # half of the current K
                                   else getattr(self, "shift_hi", hi))) if tau is not None else (None, None)
        svc = cp.conj(sv)
        sph = self.sph_cp
        ik = cp.stack([cp.broadcast_to(self.ik[a], (self.D,) * 3) for a in range(3)])
        g_rot = cp.zeros((self.n, 3))
        g_t = cp.zeros((self.n, 3)) if tau is not None else None
        if not hasattr(self, "cross_cp"):
            self.cross_cp = cp.asarray(self.cross)
        for s0 in range(0, self.n, self.gbatch):
            s1 = min(self.n, s0 + self.gbatch)
            Pb = self.rot.rotate_range(s0, s1, R[s0:s1])          # rotated again (not stored)
            V = cp.fft.fftn(Pb, axes=(1, 2, 3))
            v = cp.real(cp.fft.ifftn(V[:, None] * ik[None], axes=(2, 3, 4)))          # (b, a, ...): spectral derivative
            del V
            dW = cp.einsum("baxyz,kaxyz->bkxyz", v, self.cross_cp)
            del v
            dFall = cp.fft.fftshift(cp.fft.fftn(dW * sph, axes=(2, 3, 4)), axes=(2, 3, 4))
            del dW
            F = cp.fft.fftshift(cp.fft.fftn(Pb * sph, axes=(1, 2, 3)), axes=(1, 2, 3))
            if tau is not None:
                ph = self.phase(tau[s0:s1])
                F = F * ph
                dFall = dFall * ph[:, None]
                del ph
            w = self.masks(R[s0:s1]).astype(cp.float64)            # masked again (not stored)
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
        sh = self.shells_vol(res)
        eta, B = sh["eta"], np.where(sh["B"] > 0, sh["B"], np.inf)
        fac = dg_of(np.asarray(eta, dtype=np.float64), self.transform)
        lo, hi = self.shell_range
        si = cp.where(S.shell_idx >= 0, S.shell_idx, 0)

        def vox_w(hi_):
            sel = np.zeros(S.n_shells); sel[lo:hi_] = 1.0
            if SHELL_W is not None:
                sel = sel * np.asarray(SHELL_W, dtype=np.float64)[:S.n_shells]
            wa, wb = cp.asarray(sel * fac / B), cp.asarray(sel * fac * eta / B)
            return cp.where(ok, wa[si], 0.0), cp.where(ok, wb[si], 0.0)
        wA, wB = vox_w(hi)
        wAt, wBt = vox_w(min(hi, ((hi - 1) // 2 + 1) if getattr(self, "shift_half", False)   # half of the current K
                                   else getattr(self, "shift_hi", hi))) if tau is not None else (None, None)
        svc = cp.conj(sv)
        sph = self.sph_cp
        ik = cp.stack([cp.broadcast_to(self.ik[a], (self.D,) * 3) for a in range(3)])
        g_rot = cp.zeros((self.n, 3))
        g_t = cp.zeros((self.n, 3)) if tau is not None else None
        if not hasattr(self, "cross_cp"):
            self.cross_cp = cp.asarray(self.cross)
        for s0 in range(0, self.n, self.gbatch):
            s1 = min(self.n, s0 + self.gbatch)
            Pb = self.rot.rotate_range(s0, s1, R[s0:s1])
            V = cp.fft.fftn(Pb, axes=(1, 2, 3))
            v = cp.real(cp.fft.ifftn(V[:, None] * ik[None], axes=(2, 3, 4)))
            del V
            dW = cp.einsum("baxyz,kaxyz->bkxyz", v, self.cross_cp)
            del v
            dFall = cp.fft.fftshift(cp.fft.fftn(dW * sph, axes=(2, 3, 4)), axes=(2, 3, 4))
            del dW
            F = cp.fft.fftshift(cp.fft.fftn(Pb * sph, axes=(1, 2, 3)), axes=(1, 2, 3))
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


def run(P, mask, R_start, outdir, maxIter=100, maxRejectStreak=20, mask_kind=MASK_KIND,
        log=print, variant=None, tau_start=None, alpha_t0=ALPHA_T0, return_tau=False, ckpt=None, ckpt_every=5, sphere_width=None, sym=None, sym_noise="copies", prior=None, shift_ctl=None, soft=None, k_update=None, settings=None):
    """Runs the optimisation and returns (R, val_list, max_val_list, accepted), with tau as a fifth value if return_tau.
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
    measures K at the current poses with RELION and may raise K (Objective.set_shells); the current poses are then re-scored and that J becomes the
    acceptance baseline (a rise at a stop cancels the stop); its state goes into the checkpoint.
    settings: objective.settings.RunSettings (None: the defaults); the run's objective keeps it.
    sym, sym_noise, soft: not supported (Objective asserts sym None, sym_noise "copies" and soft None)."""
    import cupy as cp
    from sfsc_refine.optimise.so3 import so3_exp_map
    v = dict(VARIANT, **(variant or {}))
    assert set(v) == set(VARIANT), v
    t0 = time.time()
    obj = Objective(P, mask, mask_kind, weights=v["weights"], gate=v["gate"], grad_fields=v["grad_fields"], transform=v["transform"],
                    sphere_width=sphere_width, sym=sym, sym_noise=sym_noise, soft=soft, settings=settings)
    if k_update is not None:                           # a rise of K in this run sets this objective's shells (KRatchet.apply),
        k_update.objective = obj                       # also when a checkpoint resume below restores K; cleared by run_pass
    if k_update is not None and getattr(k_update, "turn", None) is not None:   # two halves take turns on the GPU
        # the ratchet frees and rebuilds the GPU arrays; optimise.passes.run_pass clears these at the pass end (otherwise they
        # keep each pass's objective alive)
        k_update.gpu_release, k_update.gpu_rebuild = obj.release_gpu, obj.rebuild_gpu
    free_r = None if obj.sym is None else obj.sym.free_rot        # the gauge directions left by the symmetry (None: all three)
    free_t = None if obj.sym is None else obj.sym.free_shift
    if obj.sym is not None:
        log(f"[ga] symmetry {obj.sym.name} (order {obj.sym.order}, mode {obj.sym_mode}, noise term {obj.sym_noise}); gauge directions: rotation "
            f"{free_r.shape[1]}, shift {free_t.shape[1]}")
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
    fp = f"sfsc_stream|n{n}|shells{obj.shell_range[0]}-{obj.shell_range[1]}|{sorted(v.items())}|at{alpha_t0}|{mask_kind}|sw{sphere_width}"
    if obj.vol:                                        # weight volumes
        fp += f"|wvol{len(obj.wvol)}|c{obj.wscale:.6f}|eps{float(obj.settings.weps):g}|wd{WDIFF:g}"
    if SHELL_W is not None:                            # FSC-weighted shells
        fp += "|shellw" + ",".join(f"{x:.6g}" for x in np.asarray(SHELL_W)[:obj.shell_range[1]])
        log(f"[ga] shell weights (M50): {np.round(np.asarray(SHELL_W)[:obj.shell_range[1]], 3).tolist()}")
    if obj.sym is not None:
        fp += f"|sym{obj.sym.name}" + ("" if obj.sym_noise == "copies" else f"|noise-{obj.sym_noise}")
    if k_update is not None:                           # the K ratchet
        fp += k_update.fingerprint
    if soft is not None:                               # soft poses (not supported)
        fp += f"|soft{sorted(soft.items())}"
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
    if obj.soft is not None:                          # soft poses (unreachable): the first E-step, then J at those weights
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
        g_ = gauge_project(g_, free_r)
        if trans:
            gt_ = gauge_project(gt_, free_t)
        return vb_, st_b, g_, gt_
    g, gt = grad(R, state)
    gauge = float(np.linalg.norm(g.sum(0)) / np.linalg.norm(g, axis=1).sum())      # gauge share of the raw gradient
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
            if obj.soft is not None and obj.soft_dynamic:   # soft poses (unreachable): E-step, then J and the gradient at the
                                                            # new weights; J becomes the baseline (not with beta 0)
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


guard(__import__("sys").modules[__name__])   # the old module settings raise (objective.settings.MOVED)
