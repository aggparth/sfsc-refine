#!/usr/bin/env python3
"""A coarse global search for starting poses: exhaustive rotational search with FFT shift search, on a GPU.

Purpose: starting poses for the SFSC alignment without EMAN2's or RELION's iterations. It is a standard design: exhaustive
rotational search with FFT shift search against a low-resolution average, scored by a correlation restricted to each particle's
measured Fourier region (constrained correlation: Foerster et al. 2008, doi 10.1016/j.jsb.2007.07.006), in small Fourier-cropped
boxes. The gradient stage (pipelines.real_data --start=stored:global) does the refinement.

One half at a time (halves stay independent). Inside the half the particles are split into two sub-groups, e (even position)
and o (odd position); each sub-group is searched against the average of the OTHER sub-group, so no particle is scored against
an average that contains it.

Per round, with poses (R_i, tau_i) (the aligned particle is u_i shifted by R_i tau_i, then w_i(x) = u_i(R_i x)):
  1. averages  A_e, A_o = fsc.averages.half_sums + average(..., "divide") of each sub-group at the current poses (the package's
               rotation, wedge and shift code, full box), times the soft sphere.
  2. weights   F_r = FSC(A_e, A_o) per shell; C_r = clip(2 F_r / (1 + F_r), 0, 1) for r <= K and up to the first shell with
               F_r < 0.143, but C_r = 1 for r <= KMIN (the first rounds have no signal beyond the lowest shells); divided by the
               mean particle power of the shell (whitening).
  3. crop      particles, wedge and averages Fourier-cropped to Dc = 2 (K + margin) + 1 voxels.
  4. search    for each candidate rotation R: ref_R(y) = A(R^T (y - c) + c) (the average turned into the particle's frame, where
               the wedge W is fixed); cc(s) = IFFT[ w W F_i conj(FFT ref_R) ](s); score = max over |s| <= max_shift of
               cc / sqrt(sum w W |FFT ref_R|^2). The best (R, s) per particle is kept. The particle then sits at ref_R(y - s), so
               the centring shift is d = -s (optimise.trans_align.shift_volumes moves by +d), in full-box voxels d = -s D / Dc,
               and tau = R^T d.
     global rounds: one rotation grid for all particles (directions on a Fibonacci sphere x in-plane angles; step `step` deg);
     local rounds:  per particle, R_i exp(v) for rotation vectors v on a cubic grid of spacing `step` within `radius` deg.
Schedule (default): global 15 deg x 6 rounds (a synthetic test from identity settles after 4-5), local 7.5 deg within 22.5 deg,
local 3.75 deg within 11.25 deg. The search stops at its hand-over point, --handover=STEP: the end of the rounds of grid step STEP
(deg); the final poses are the poses there, and the SFSC alignment starts from them (pipelines.real_data / pipelines.simulated
--start=global-search):
  --handover=7.5 (default)  the 6 global rounds and the 7.5 deg round (7 rounds)
  --handover=15             the 6 global rounds only
  --handover=3.75 (or full) the whole schedule (8 rounds)
(the default since 12 Dec 2026; until then the search always ran the whole schedule).
Within a round the sub-groups are updated in sequence: e against the average of o, then o against
the average of the new e (searching both against the other's old average leaves two interleaved frames that swap every round).

Both modes search both halves together, round by round (search_dk; each round is search_half on one half):
  --mode=dk (default)     Dynamic K: after every round K <- max(K, the gold check between halves), never lower, K >= KMIN; the K
                          a round uses is capped by what its grid step resolves, K_round = min(K, max(KMIN, int(CAP_FACTOR /
                          step_rad))), with CAP_FACTOR None (no cap) by default
  --mode=fixed            K = the gold check between the halves at the identity poses (kratchet.gold_k0, RELION), kept for every
                          round; --fixed-k=N sets K by hand, with no check (--fixed-k alone means --mode=fixed)
(Dynamic K is the default since 12 Dec 2026, the K rule of the SFSC alignment; until then --mode=fixed was.)
Weights: C_r = 1 for r <= KMIN, clip(2F/(1+F), 0, 1) up to K, from the FSC between the half's two sub-groups; --subgroup-cut also
sets C_r = 0 from the first shell above KMIN where that FSC falls below 0.143 (the earlier rule). The synthetic tests use a
sub-group FSC check instead of RELION.

Output <run>/<set>/<half>/<tag>/ (simulated sets: <run>/c<c>/<half>/<tag>/; tag default gs2_fixed | gs2_dk): final_R.npy,
final_tau.npy (package convention, relative to the particles as stored), particle_index.npy, start_R.npy (identity: the search
starts from identity for every set), rounds/round_NN_R.npy and _tau.npy (the poses after every round), record.json (schedule, K
rule, hand-over point, per-round scores, weights, FSC of the sub-groups, share of particles moved by more than 1 deg, minutes).
Hand-over arms <tag>_after15, <tag>_after7p5, <tag>_after3p75 for the grid steps that ran: the poses after the last round of each
step, as stored arms from which the SFSC alignment can also start (pipelines.real_data --start=stored:<arm>, pipelines.simulated
--start=stored:<arm>; e.g. after a --handover=3.75 search, --start=stored:gs2_dk_after15 without searching again).
K-check files in <unit>/<tag>_kwork/.

    python -m sfsc_refine.pipelines.global_search --selftest [--n=32 --D=33 --noise=1.0]   (synthetic check, writes nothing)
    python -m sfsc_refine.pipelines.global_search --selftest-dk [--n=64 --D=33 --noise=1.0]   (the same for the Dynamic K mode)
    python -m sfsc_refine.pipelines.global_search --selftest-rounds [--n=64 --D=33 --noise=1.0]  (the round-by-round path; both modes)
    python -m sfsc_refine.pipelines.global_search --resume=RUN --set=SET [--data=DIR] [--handover=7.5|15|3.75] [--mode=dk|fixed]
                              [--fixed-k=N] [--subgroup-cut] [--margin=3 --max-shift=6 --tag=T --schedule=default|short]
    python -m sfsc_refine.pipelines.global_search --resume=RUN --dataset=cone40_loc10 --clusters=0 --relion-work=RUN [...]   (simulated)
    [--n=N: the first N particles of each half; --scratch=DIR: outputs under DIR, not in RUN (timing smoke tests)]
"""
import json
from pathlib import Path
import math
import sys
import time

import numpy as np
from sfsc_refine import naming
from sfsc_refine.utils.errors import UserError, program

KMIN = 3
SCHEDULE = tuple(("global", 15.0, None) for _ in range(6)) + (("local", 7.5, 22.5), ("local", 3.75, 11.25))   # 6 global rounds: the
# synthetic test from identity settles after 4-5


# ---------------------------------------------------------------- rotations
def rot_from_vec(v):
    """Rodrigues: exp of the rotation vector v (radians)."""
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(v, dtype=float) / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * (Kx @ Kx)


def so3_grid(step_deg):
    """Near-uniform rotations at about step_deg: N directions on a Fibonacci sphere (area per point = step^2) times
    360 / step in-plane angles. R = (rotation taking e_z to the direction) . Rz(psi). 15 deg: 183 x 24 = 4392."""
    st = math.radians(step_deg)
    nd = max(1, int(round(4 * math.pi / st ** 2)))
    npsi = max(1, int(round(2 * math.pi / st)))
    ga = math.pi * (3 - math.sqrt(5))
    out = []
    for j in range(nd):
        z = 1 - (2 * j + 1) / nd
        r = math.sqrt(max(0.0, 1 - z * z))
        d = np.array([r * math.cos(ga * j), r * math.sin(ga * j), z])
        ax = np.cross([0, 0, 1.0], d)
        s = np.linalg.norm(ax)
        A = np.eye(3) if s < 1e-12 and z > 0 else (np.diag([1.0, -1.0, -1.0]) if s < 1e-12 else rot_from_vec(ax / s * math.atan2(s, z)))
        for p in range(npsi):
            a = 2 * math.pi * p / npsi
            Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
            out.append(A @ Rz)
    return np.array(out)


def local_offsets(step_deg, radius_deg):
    """exp(v) for rotation vectors v on a cubic grid of spacing step within the ball of radius (the identity included)."""
    m = int(math.floor(radius_deg / step_deg + 1e-9))
    g = np.arange(-m, m + 1) * math.radians(step_deg)
    return np.array([rot_from_vec([a, b, c]) for a in g for b in g for c in g if math.sqrt(a * a + b * b + c * c) <= math.radians(radius_deg) + 1e-9])


def ang_deg(R):
    return math.degrees(math.acos(min(1.0, max(-1.0, (np.trace(R) - 1) / 2))))


# ---------------------------------------------------------------- Fourier helpers (numpy; small arrays)
def shell_index(D):
    g = np.arange(D) - D // 2
    return np.rint(np.sqrt(sum(a ** 2 for a in np.meshgrid(g, g, g, indexing="ij")))).astype(int)


def crop_centred(Fs, Dc):
    """Central Dc^3 of a centred (fftshifted) D^3 array; Dc odd."""
    c, h = Fs.shape[0] // 2, Dc // 2
    return Fs[c - h:c + h + 1, c - h:c + h + 1, c - h:c + h + 1]


def fcrop_real(v, Dc):
    """Real volume Fourier-cropped to Dc^3 (same field of view, larger voxels), mean value kept."""
    D = v.shape[0]
    F = crop_centred(np.fft.fftshift(np.fft.fftn(v)), Dc)
    return np.real(np.fft.ifftn(np.fft.ifftshift(F))) * (Dc / D) ** 3


def soft_sphere(D, frac_in=0.40, frac_out=0.48):
    c = D // 2
    ax = np.arange(D) - c
    r = np.sqrt(ax[:, None, None] ** 2 + ax[None, :, None] ** 2 + ax[None, None, :] ** 2)
    m = np.clip((frac_out * D - r) / (frac_out * D - frac_in * D), 0, 1)
    return 0.5 - 0.5 * np.cos(np.pi * m)


def fsc(a, b):
    D = a.shape[0]
    A, B = np.fft.fftshift(np.fft.fftn(a)), np.fft.fftshift(np.fft.fftn(b))
    sh = shell_index(D).ravel()
    n = D // 2 + 1
    num = np.bincount(sh, np.real(A * np.conj(B)).ravel(), minlength=sh.max() + 1)[:n]
    da = np.bincount(sh, (np.abs(A) ** 2).ravel(), minlength=sh.max() + 1)[:n]
    db = np.bincount(sh, (np.abs(B) ** 2).ravel(), minlength=sh.max() + 1)[:n]
    return num / np.sqrt(np.maximum(da * db, 1e-300))


def shell_weights(F, K, cut=True):
    """C_r of the module docstring (index = shell), zero at shell 0 and beyond K. cut=True (the earlier rule): zero from the first
    shell r > KMIN where the sub-groups' FSC falls below 0.143; cut=False (the default of the command line): no stop, K alone
    limits the shells."""
    C = np.zeros(len(F))
    live = True
    for r in range(1, min(K, len(F) - 1) + 1):
        if r <= KMIN:
            C[r] = 1.0
            continue
        if cut:
            live = live and F[r] >= 0.143
        C[r] = float(np.clip(2 * F[r] / (1 + F[r]), 0, 1)) if live else 0.0
    return C


# ---------------------------------------------------------------- the search (cupy)
class Searcher:
    """Holds one sub-group's cropped particle transforms and the wedge in the particle frame."""

    def __init__(self, Pc, Wc, max_shift):
        import cupy as cp
        self.cp = cp
        self.Dc = Pc.shape[-1]
        sph = cp.asarray(soft_sphere(self.Dc))
        self.F = cp.fft.fftn(cp.asarray(Pc, dtype=cp.float32) * sph[None].astype(cp.float32), axes=(1, 2, 3))     # (n, Dc, Dc, Dc)
        self.W = cp.asarray(np.fft.ifftshift(np.asarray(Wc) >= 0.5), dtype=cp.float32)                            # numpy frequency order
        sh = np.fft.ifftshift(shell_index(self.Dc))
        self.sh = cp.asarray(sh)
        pw = cp.asnumpy((cp.abs(self.F) ** 2 * self.W[None]).mean(0))
        cnt = np.bincount(sh.ravel(), cp.asnumpy(self.W).ravel(), minlength=sh.max() + 1)
        self.power = np.bincount(sh.ravel(), pw.ravel(), minlength=sh.max() + 1) / np.maximum(cnt, 1)             # mean particle power per shell
        g = np.fft.fftfreq(self.Dc) * self.Dc                                                                     # signed shift coordinates
        r2 = sum(a ** 2 for a in np.meshgrid(g, g, g, indexing="ij"))
        self.inrange = cp.asarray(r2 <= max_shift ** 2)
        self.g = g
        self.c = self.Dc // 2

    def set_reference(self, ref_c, C):
        cp = self.cp
        self.ref = cp.asarray(ref_c, dtype=cp.float32)
        w = np.zeros(int(self.sh.max()) + 1)
        n = min(len(C), len(w))
        w[:n] = np.asarray(C)[:n] / np.maximum(self.power[:n], 1e-30)
        self.wW = cp.asarray(w, dtype=cp.float32)[self.sh] * self.W

    def turned(self, R):
        """FFT of ref_R(y) = ref(R^T (y - c) + c), and its weighted norm."""
        cp = self.cp
        from cupyx.scipy import ndimage as ndi
        M = cp.asarray(np.asarray(R).T, dtype=cp.float64)
        off = self.c - M @ cp.full(3, float(self.c))
        FR = cp.fft.fftn(ndi.affine_transform(self.ref, M, offset=off, order=1, mode="constant", cval=0.0))
        nrm = cp.sqrt(cp.sum(self.wW * cp.abs(FR) ** 2)) + 1e-30
        return FR, nrm

    def score(self, FR, nrm, idx=None):
        """(best score, best shift s in cropped voxels) for the particles idx (all when None) against one turned reference."""
        cp = self.cp
        F = self.F if idx is None else self.F[idx]
        cc = cp.real(cp.fft.ifftn(F * (cp.conj(FR) * self.wW)[None], axes=(1, 2, 3)))
        cc = cp.where(self.inrange[None], cc, -cp.inf).reshape(len(F), -1)
        j = cp.argmax(cc, axis=1)
        best = cc[cp.arange(len(F)), j] / nrm
        return cp.asnumpy(best), cp.asnumpy(j)

    def shift_of(self, j):
        a, b, c = np.unravel_index(j, (self.Dc,) * 3)
        return np.stack([self.g[a], self.g[b], self.g[c]], axis=-1)

    def global_round(self, grid):
        n = self.F.shape[0]
        best, bR, bj = np.full(n, -np.inf), np.zeros(n, dtype=int), np.zeros(n, dtype=int)
        for k, R in enumerate(grid):
            s, j = self.score(*self.turned(R))
            up = s > best
            best[up], bR[up], bj[up] = s[up], k, j[up]
        return best, grid[bR], self.shift_of(bj)

    def local_round(self, Rcur, offsets):
        n = self.F.shape[0]
        best, bR, bs = np.full(n, -np.inf), np.array(Rcur, dtype=float).copy(), np.zeros((n, 3))
        for i in range(n):
            for E in offsets:
                R = Rcur[i] @ E
                s, j = self.score(*self.turned(R), idx=[i])
                if s[0] > best[i]:
                    best[i], bR[i], bs[i] = s[0], R, self.shift_of(j)[0]
        return best, bR, bs


def sub_average(P, mask, R, tau):
    """Divide average of a group at its poses, by the package's own code (rotation, wedge, shifts), times the soft sphere."""
    from sfsc_refine.fsc import averages as rs
    return rs.average(rs.half_sums(P, mask, R, tau), "divide") * soft_sphere(P.shape[-1])


def search_half(P, mask, R0=None, tau0=None, K=8, margin=3, max_shift=6.0, schedule=SCHEDULE, log=print, subgroup_cut=True):
    """Poses (R, tau) of one half by the schedule. P (n, D, D, D); mask: the set's wedge mask file array (centred Fourier grid).
    max_shift in full-box voxels. subgroup_cut: shell_weights' cut (the command line's default: off). Returns (R, tau, info)."""
    P = np.asarray(P, dtype=np.float64)
    n, D = len(P), P.shape[-1]
    Dc = min(D if D % 2 else D - 1, 2 * (K + margin) + 1)
    sc = D / Dc
    R = np.tile(np.eye(3), (n, 1, 1)) if R0 is None else np.asarray(R0, dtype=float).copy()
    tau = np.zeros((n, 3)) if tau0 is None else np.asarray(tau0, dtype=float).copy()
    grp = [np.arange(0, n, 2), np.arange(1, n, 2)]
    Wc = crop_centred(np.asarray(mask, dtype=float), Dc)
    info = dict(K=K, margin=margin, box=D, cropped_box=Dc, max_shift_vox=max_shift, schedule=[list(s) for s in schedule],
                subgroup_cut=bool(subgroup_cut), rounds=[])
    for rnd, (kind, step, radius) in enumerate(schedule, 1):
        t0 = time.time()
        avg = [sub_average(P[g], mask, R[g], tau[g]) for g in grp]
        F = fsc(avg[0], avg[1])
        C = shell_weights(F, K, cut=subgroup_cut)
        from sfsc_refine.optimise import trans_align as ta
        # the particles of this round: the stored particles moved by the current shift, so that the search finds the remainder
        d_old = np.einsum("nij,nj->ni", R, tau)                         # the raw shift applied before this round
        Pm = ta.shift_volumes(P, d_old)
        Pc = np.stack([fcrop_real(p, Dc) for p in Pm])
        Rold, d_add, scores = R.copy(), np.zeros((n, 3)), np.zeros(n)
        # sequential: e is searched against the average of o, then o against the average of
        # the NEW e. Searching both against the other's old average leaves two interleaved frames that swap every round.
        for a, b in ((0, 1), (1, 0)):
            ref = avg[b] if a == 0 else sub_average(P[grp[b]], mask, R[grp[b]], tau[grp[b]])
            S = Searcher(Pc[grp[a]], Wc, max_shift / sc)
            S.set_reference(fcrop_real(ref, Dc), C)
            if kind == "global":
                sc_, Rb, sb = S.global_round(so3_grid(step))
            else:
                sc_, Rb, sb = S.local_round(R[grp[a]], local_offsets(step, radius))
            del S
            scores[grp[a]] = sc_
            d_add[grp[a]] = -sb * sc                                    # centring shift of the already-shifted particle, full-box voxels
            R[grp[a]] = Rb
            tau[grp[a]] = np.einsum("nji,nj->ni", Rb, d_old[grp[a]] + d_add[grp[a]])   # tau = R^T d_total
        moved = [ang_deg(Rold[i].T @ R[i]) for i in range(n)]
        info["rounds"].append(dict(round=rnd, kind=kind, step_deg=step, radius_deg=radius, fsc_subgroups=[round(float(x), 4) for x in F[:K + 2]],
                                   weights=[round(float(x), 4) for x in C[:K + 1]], score_median=float(np.median(scores)),
                                   rotation_change_median_deg=float(np.median(moved)), shift_step_median_vox=float(np.median(np.linalg.norm(d_add, axis=1))),
                                   moved_over_1deg_share=float(np.mean(np.asarray(moved) > 1.0)),      # how many particles a round still moves
                                   minutes=(time.time() - t0) / 60))
        log(f"[global] round {rnd} ({kind}, {step} deg): score median {np.median(scores):.4f}, rotation change median {np.median(moved):.1f} deg, "
            f"shift step median {np.median(np.linalg.norm(d_add, axis=1)):.2f} vox, sub-group FSC shells 1-{K}: "
            f"{np.round(F[1:K + 1], 2).tolist()} [{(time.time() - t0) / 60:.1f} min]")
    return R, tau, info


# ---------------------------------------------------------------- synthetic self-test (writes nothing)
def selftest(n=32, D=33, noise=1.0, seed=20261117):
    """Random blobs volume V; particle i = V turned by a random R_i^T (so that its pose is R_i), shifted, wedge applied, noise added.
    Passes if, after the search from identity, the poses agree with the truth up to one common rotation: the median angle of
    R_found_i^T R_true_i from their common value is below 2 x the last step. The raw shift residual is printed, not gated (a common
    shift of the average appears in it)."""
    from sfsc_refine.objective import shell_sfsc as oc
    from sfsc_refine.optimise import trans_align as ta
    rng = np.random.default_rng(seed)
    c = D // 2
    g = np.arange(D) - c
    X = np.stack(np.meshgrid(g, g, g, indexing="ij"))
    V = np.zeros((D, D, D))
    for _ in range(9):
        p = rng.normal(0, D / 9, 3)
        V += rng.uniform(0.5, 1.5) * np.exp(-((X - p[:, None, None, None]) ** 2).sum(0) / (2 * (D / 16) ** 2))
    V -= V.mean()
    Q = np.sqrt(X[0] ** 2 + X[2] ** 2)
    wedge = ((np.degrees(np.arctan2(np.abs(X[0]), np.abs(X[2]))) <= 60) | (Q < 0.5)).astype(np.float64)   # beam = axis 0, tilt axis = axis 1
    Rt = np.array([rot_from_vec(v) for v in rng.normal(0, 1.2, (n, 3))])
    dt = rng.uniform(-2, 2, (n, 3))
    P = np.empty((n, D, D, D))
    for i in range(n):
        u = oc.rotate_volume(V, Rt[i].T, "constant")                    # u(y) = V(R^T y): the particle whose pose is R
        u = ta.shift_volumes(u[None], -dt[None, i])[0]                  # displaced by -d, so that the centring shift is +d
        F = np.fft.fftshift(np.fft.fftn(u)) * wedge
        u = np.real(np.fft.ifftn(np.fft.ifftshift(F)))
        P[i] = u + rng.normal(0, noise * u.std(), u.shape)
    R, tau, info = search_half(P, wedge, K=8, margin=3, max_shift=5.0)
    G = np.array([R[i].T @ Rt[i] for i in range(n)])                    # constant if the poses agree up to a common rotation ...
    H = np.array([Rt[i] @ R[i].T for i in range(n)])                    # ... on the other side
    def spread(M):
        ref = M[0]
        return float(np.median([ang_deg(ref.T @ m) for m in M[1:]]))
    sg, sh_ = spread(G), spread(H)
    d = np.einsum("nij,nj->ni", R, tau)
    side = "R_found^T R_true" if sg <= sh_ else "R_true R_found^T"
    res = d - dt                                                        # raw shifts live in each particle's own frame: no common rotation
    print(json.dumps(dict(n=n, D=D, noise=noise, common_rotation_side=side, median_angle_from_common_deg=min(sg, sh_),
                          other_side_deg=max(sg, sh_), shift_residual_median_vox=float(np.median(np.linalg.norm(res, axis=1))),
                          rounds=[(r["kind"], r["step_deg"], round(r["score_median"], 4), round(r["rotation_change_median_deg"], 1)) for r in info["rounds"]]), indent=1))
    ok = min(sg, sh_) < 2 * SCHEDULE[-1][1]
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


# ======================================================================= Dynamic K mode (same score, K by Dynamic K)
# Each round is search_half unchanged (constrained correlation, FSC shell weights, sub-group order); between rounds K <- max(K, the
# gold check between halves) as in Dynamic K between halves (kratchet.gold_k0, RELION), never lower, K >= KMIN; the K a round uses
# is capped by what its grid step resolves, K_round = min(K, max(KMIN, int(CAP_FACTOR / step_rad))) (None = no cap).
CAP_FACTOR = None                              # none: in the synthetic test, median angle from a common rotation (halves A / B, deg): no cap 2.47 / 2.84, factor 2.5 3.73 / 2.82, factor 2.0 2.53 / 3.26; fixed K 8 3.69 / 2.74
SCHEDULES = {"default": SCHEDULE, "short": (("global", 15.0, None),)}   # short: one global round, for command tests
HANDOVER = "7.5"     # the default hand-over point of the default schedule (12 Dec 2026; the whole schedule until then)


def k_round(K, step, cap):
    """The K a round uses: the Dynamic K, capped by what the round's grid step resolves (cap None: no cap)."""
    return K if cap is None else min(K, max(KMIN, int(cap / math.radians(step))))


def search_dk(P, mask, halves, k_check, schedule=SCHEDULE, margin=3, max_shift=6.0, cap="module", log=print,
              k_update=True, fixed_k=None, subgroup_cut=True, keep_rounds=None):
    """Both halves from identity, round by round with search_half (one round each); K by Dynamic K between halves (k_check after every
    round, never lower), the round's K capped by its grid step. halves: {h: particle indices}; k_check(round, R, tau) -> (K, record).
    k_update=False = the fixed mode (K from the check at the identity poses, kept; no checks after the rounds);
    fixed_k=N sets K by hand (no check at all; k_check may be None); subgroup_cut as search_half; keep_rounds: a list that receives
    {h: (R, tau)} after every round. The defaults are the Dynamic K mode of 6 Dec."""
    R = {h: np.tile(np.eye(3), (len(i), 1, 1)) for h, i in halves.items()}
    tau = {h: np.zeros((len(i), 3)) for h, i in halves.items()}
    cap = CAP_FACTOR if cap == "module" else cap
    if fixed_k is not None:
        K0, rec0, rule = int(fixed_k), dict(rule="set by hand (--fixed-k)"), "set by hand"
    else:
        K0, rec0 = k_check(0, R, tau)
        rule = "Dynamic K between halves" if k_update else "between halves at the identity poses, kept"
    K = max(int(K0), KMIN)
    upd = k_update and fixed_k is None
    info = dict(mode="dk" if upd else "fixed", k_rule=rule, subgroup_cut=bool(subgroup_cut), score="constrained correlation (search_half)",
                K0=int(K0), cap_factor=cap, margin=margin, max_shift_vox=max_shift, schedule=[list(x) for x in schedule],
                k_checks=[dict(round=0, K=int(K0), **rec0)], rounds=[])
    log(f"[global-{info['mode']}] K0 {K0} ({rule}) -> K {K}; sub-group cut {'on' if subgroup_cut else 'off'}")
    for rnd, (kind, step, radius) in enumerate(schedule, 1):
        Kd, Kr = K, k_round(K, step, cap)
        hr = {}
        for h, idx in halves.items():
            R[h], tau[h], ih = search_half(P[idx], mask, R0=R[h], tau0=tau[h], K=Kr, margin=margin, max_shift=max_shift,
                                           schedule=((kind, step, radius),), log=lambda m: None, subgroup_cut=subgroup_cut)
            hr[h] = ih["rounds"][0]
        if upd:
            Kn, rec = k_check(rnd, R, tau)
            K = max(K, int(Kn))
            info["k_checks"].append(dict(round=rnd, K=int(Kn), **rec))
        else:
            Kn = None
        info["rounds"].append(dict(round=rnd, kind=kind, step_deg=step, radius_deg=radius, K_dynamic=Kd, K_used=Kr,
                                   K_check=None if Kn is None else int(Kn), K_next=K, halves=hr))
        if keep_rounds is not None:
            keep_rounds.append({h: (R[h].copy(), tau[h].copy()) for h in halves})
        log(f"[global-{info['mode']}] round {rnd} ({kind}, {step} deg) K {Kr}: " + "; ".join(
            f"{h} score {hr[h]['score_median']:.4f}, change {hr[h]['rotation_change_median_deg']:.1f} deg "
            f"({100 * hr[h]['moved_over_1deg_share']:.1f} % > 1 deg), {hr[h]['minutes']:.1f} min" for h in hr)
            + ("" if Kn is None else f"; K check {Kn} -> K {K}"))
    return R, tau, info


def handover_points(schedule):
    """[(name suffix, round number)]: after the last round of each grid step, in order (default: after15 = round 6, after7p5 = 7,
    after3p75 = 8)."""
    out = []
    for rnd, (kind, step, radius) in enumerate(schedule, 1):
        nxt = schedule[rnd][1] if rnd < len(schedule) else None
        if nxt != step:
            out.append(("after" + (f"{step:g}".replace(".", "p")), rnd))
    return out


def cut_schedule(schedule, handover):
    """The schedule up to its hand-over point `handover`, the grid step in deg as text ('15', '7.5', '3.75' for the default
    schedule; 'full' or None: the whole schedule): the rounds up to the last round of that step. Another value stops the program."""
    if handover in (None, "full"):
        return tuple(schedule)
    points = handover_points(schedule)
    names = [f"{schedule[rnd - 1][1]:g}" for _, rnd in points]
    try:
        want = f"{float(handover):g}"
    except ValueError:
        want = None
    if want not in names:
        raise UserError(f"--handover={handover}: one of {', '.join(names)} (the grid steps of this schedule, deg) or full")
    return tuple(schedule[:points[names.index(want)][1]])


def settings(args):
    """(mode, fixed K or None, tag, schedule name, schedule up to the hand-over point, hand-over name) from the options. Defaults:
    --mode=dk (--fixed-k=N alone: --mode=fixed), --handover=7.5 on the default schedule (other schedules: the whole schedule)."""
    fixed_k = int(args["fixed-k"]) if "fixed-k" in args else None
    mode = args.get("mode", "fixed" if fixed_k is not None else "dk")
    if mode not in ("fixed", "dk"):
        raise UserError(f"--mode={mode}: dk or fixed")
    if mode == "dk" and fixed_k is not None:
        raise UserError("--fixed-k goes with --mode=fixed")
    tag = args.get("tag", "gs2_dk" if mode == "dk" else "gs2_fixed")
    sname = args.get("schedule", "default")
    if sname not in SCHEDULES:
        raise UserError(f"--schedule={sname}: one of {', '.join(SCHEDULES)}")
    schedule = cut_schedule(SCHEDULES[sname], args.get("handover", HANDOVER if sname == "default" else None))
    return mode, fixed_k, tag, sname, schedule, handover_points(schedule)[-1][0]


def selftest_rounds(n=64, D=33, noise=1.0, seed=20261211, schedule=SCHEDULE):
    """Synthetic test of the round-by-round path (writes nothing). Gating (the exit code): (1) the new round-by-round path with K set by hand to 8 and the
    sub-group cut gives the poses of the old per-half path (search_half with the whole schedule): largest angle below 1e-6 deg
    (small-angle exact measure 2 asin(|R1 - R2|_F / (2 sqrt 2)); arccos is limited to ~1e-6 deg near 0), or (rounding fallback, plan
    section 5) at least 99 % of particles per half within 1e-3 deg; (2) the saved rounds: one per round, the last equal to the final
    poses; the default schedule's hand-over points. Reported, not gating (method quality is a question for real
    data, and a coarse synthetic result must not stop a run): the fixed mode (K from the check at identity, kept; synthetic sub-group K check) and
    Dynamic K, both without the cut, from identity: median angle from one common rotation against 2 x the last step per half."""
    P, w, Rt, dt = make_synthetic(2 * n, D, noise, seed)
    hv = {"A": np.arange(0, 2 * n, 2), "B": np.arange(1, 2 * n, 2)}
    quiet = lambda m: None
    res, ok = {}, True
    old = {h: search_half(P[idx], w, K=8, margin=3, max_shift=5.0, log=quiet, schedule=schedule)[:2] for h, idx in hv.items()}
    kept = []
    Rn, tn, _ = search_dk(P, w, hv, None, schedule=schedule, max_shift=5.0, log=quiet, fixed_k=8, subgroup_cut=True, keep_rounds=kept)
    for h in hv:
        a = np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(old[h][0] - Rn[h], axis=(1, 2)) / (2 * np.sqrt(2)), 0, 1)))
        exact = float(a.max()) < 1e-6
        frac = float(np.mean(a < 1e-3))
        res[f"equal_{h}"] = dict(largest_deg=float(a.max()), share_within_1e_3_deg=frac, exact=exact)
        ok &= exact or frac >= 0.99
    ok &= len(kept) == len(schedule) and all(np.array_equal(kept[-1][h][0], Rn[h]) for h in hv)
    res["rounds_saved"] = len(kept)
    for lab, upd in (("fixed_between_halves", False), ("dynamic_K", True)):
        R, tau, info = search_dk(P, w, hv, subgroup_k_check(P, hv, w), schedule=schedule, max_shift=5.0, log=quiet, k_update=upd,
                                 subgroup_cut=False)
        sp = {h: common_spread(R[h], Rt[hv[h]]) for h in hv}
        res[lab] = dict(spread_deg=sp, K_per_round=[r["K_used"] for r in info["rounds"]], mode=info["mode"], k_rule=info["k_rule"])
        res[lab]["below_2x_last_step"] = all(sp[h] < 2 * schedule[-1][1] for h in hv)        # reported, not gating
    res["handover_points"] = handover_points(schedule)
    if schedule == SCHEDULE:
        ok &= res["handover_points"] == [("after15", 6), ("after7p5", 7), ("after3p75", 8)]
    print(json.dumps(res, indent=1))
    print("SELFTEST-ROUNDS", "PASS" if ok else "FAIL")
    return ok


def selftest_dk(n=64, D=33, noise=1.0, seed=20261206):
    """Synthetic test (writes nothing): the search with the fixed K 8 and the Dynamic K mode (sub-group K check: no RELION files in
    the test) on the same two halves from identity. Passes if the Dynamic K mode's median angle from one common rotation is below
    2 x the last step in both halves (the self-test rule) and within 1 deg of the fixed-K result."""
    P, w, Rt, dt = make_synthetic(2 * n, D, noise, seed)
    hv = {"A": np.arange(0, 2 * n, 2), "B": np.arange(1, 2 * n, 2)}
    base = {}
    for h, idx in hv.items():
        R, tau, _ = search_half(P[idx], w, K=8, margin=3, max_shift=5.0, log=lambda m: None)
        base[h] = common_spread(R, Rt[idx])
    R, tau, info = search_dk(P, w, hv, subgroup_k_check(P, hv, w), max_shift=5.0)
    dk = {h: common_spread(R[h], Rt[hv[h]]) for h in hv}
    ok = all(dk[h] < 2 * SCHEDULE[-1][1] and dk[h] <= base[h] + 1.0 for h in hv)
    print(json.dumps(dict(fixed_K8=base, dynamic_K=dk, K_per_round=[r["K_used"] for r in info["rounds"]], cap_factor=CAP_FACTOR), indent=1))
    print("SELFTEST-DK", "PASS" if ok else "FAIL")
    return ok

def gold_k_check(P, halves, relion_work, Q, work, log=print):
    """The production K check: kratchet.gold_k0 at the given poses (RELION reconstructions of both halves, B registered onto A,
    RELION post-processing, the last shell before the first fall below 0.143, as our shell on our box); one cache per round."""
    from sfsc_refine.k_selection import kratchet as krm
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)       # gold_k0 writes its lock file there

    def f(rnd, R, tau):
        A = dict(idx=halves["A"], R=R["A"], tau=tau["A"])
        B = dict(idx=halves["B"], R=R["B"], tau=tau["B"])
        K, j, fsc_, extra = krm.gold_k0(work / f"k_round{rnd:02d}.json", work / f"k_round{rnd:02d}_work", A, B,
                                        relion_work, Q, P.shape[-1], log=log)
        return K, dict(rule="gold_k0 between halves", j=[float(x) for x in j], f=[float(x) for x in fsc_])
    return f


def subgroup_k_check(P, halves, mask, log=print):
    """Synthetic-test K check only (no RELION files there): the last shell before half A's two sub-group averages' FSC first falls
    below 0.143 (they share a frame); the production rule is gold_k_check."""
    def f(rnd, R, tau):
        idx = halves["A"]
        g = [np.arange(0, len(idx), 2), np.arange(1, len(idx), 2)]
        avg = [sub_average(P[idx][x], mask, R["A"][x], tau["A"][x]) for x in g]
        F = fsc(avg[0], avg[1])
        K = next((r - 1 for r in range(1, len(F)) if F[r] < 0.143), len(F) - 1)
        return K, dict(rule="sub-group FSC of half A (synthetic test only)", f=[round(float(x), 4) for x in F[:K + 3]])
    return f


def make_synthetic(n, D, noise, seed):
    """The self-test's particles (selftest above): n particles of one random-blobs volume, poses Rt, shifts dt, wedge, noise."""
    from sfsc_refine.objective import shell_sfsc as oc
    from sfsc_refine.optimise import trans_align as ta
    rng = np.random.default_rng(seed)
    c = D // 2
    g = np.arange(D) - c
    X = np.stack(np.meshgrid(g, g, g, indexing="ij"))
    V = np.zeros((D, D, D))
    for _ in range(9):
        p = rng.normal(0, D / 9, 3)
        V += rng.uniform(0.5, 1.5) * np.exp(-((X - p[:, None, None, None]) ** 2).sum(0) / (2 * (D / 16) ** 2))
    V -= V.mean()
    Q = np.sqrt(X[0] ** 2 + X[2] ** 2)
    wedge = ((np.degrees(np.arctan2(np.abs(X[0]), np.abs(X[2]))) <= 60) | (Q < 0.5)).astype(np.float64)
    Rt = np.array([rot_from_vec(v) for v in rng.normal(0, 1.2, (n, 3))])
    dt = rng.uniform(-2, 2, (n, 3))
    P = np.empty((n, D, D, D))
    for i in range(n):
        u = oc.rotate_volume(V, Rt[i].T, "constant")
        u = ta.shift_volumes(u[None], -dt[None, i])[0]
        F = np.fft.fftshift(np.fft.fftn(u)) * wedge
        u = np.real(np.fft.ifftn(np.fft.ifftshift(F)))
        P[i] = u + rng.normal(0, noise * u.std(), u.shape)
    return P, wedge, Rt, dt


def common_spread(R, Rt):
    """Median angle of the poses from one common rotation (the better side), as the self-test measures agreement."""
    G = np.array([R[i].T @ Rt[i] for i in range(len(R))])
    H = np.array([Rt[i] @ R[i].T for i in range(len(R))])
    sp = lambda M: float(np.median([ang_deg(M[0].T @ m) for m in M[1:]]))
    return min(sp(G), sp(H))



from sfsc_refine.utils.cli import Options                       # noqa: E402

# every option main reads (tests/cpu/test_cli.py checks this); anything else stops the program
OPTIONS = Options(values=("n", "D", "noise", "scratch", "resume", "tag", "dataset", "clusters", "set", "data", "mode",
                          "fixed-k", "margin", "max-shift", "schedule", "relion-work", "handover"),
                  flags=("selftest", "selftest-dk", "selftest-rounds", "subgroup-cut"),
                  removed={"halves": "both halves are searched together, round by round",
                           "K": "K is chosen between the halves (--mode=fixed or dk), or set by hand with --fixed-k=N"},
                  prog="sfsc-global-search")


@program
def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    OPTIONS.check()                           # stops on an unknown or malformed option
    args = dict(a.lstrip("-").split("=", 1) for a in sys.argv[1:] if "=" in a)
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest(int(args.get("n", 32)), int(args.get("D", 33)), float(args.get("noise", 1.0))) else 1)
    if "--selftest-dk" in sys.argv:
        sys.exit(0 if selftest_dk(int(args.get("n", 64)), int(args.get("D", 33)), float(args.get("noise", 1.0))) else 1)
    if "--selftest-rounds" in sys.argv:
        sys.exit(0 if selftest_rounds(int(args.get("n", 64)), int(args.get("D", 33)), float(args.get("noise", 1.0))) else 1)
    import contextlib
    from sfsc_refine.utils import run_folder as B
    from sfsc_refine.pipelines import simulated_eman2 as fca
    from sfsc_refine.objective import shell_sfsc as oc
    from sfsc_refine.utils import provenance as provenance
    from sfsc_refine.pipelines import real_data as ra
    from sfsc_refine.utils import paths as runs
    scratch = args.get("scratch")
    provenance.require_clean_tree(scratch is not None)
    out = Path(scratch) if scratch else runs.RESULTS_HOME / args["resume"]
    logs = Path(scratch) if scratch else runs.LOGS_HOME / args["resume"]
    logs.mkdir(parents=True, exist_ok=True)
    n_max = int(args["n"]) if "n" in args else None
    if "dataset" in args:                                   # simulated sets, one unit per protein
        name = args["dataset"]
        units = [(f"c{int(c)}", (lambda c=int(c): fca.load_cluster(c, dataset=name)[:2])) for c in args.get("clusters", "0,1,2,3,4").split(",")]
    else:
        name = args["set"]
        units = [(name, (lambda: ra.load(name, args.get("data"))[:2]))]
    return main_search(args, units, name, out, logs, fca, ra, oc, runs, B, contextlib, n_max)


def main_search(args, units, name, out, logs, fca, ra, oc, runs, B, contextlib, n_max):
    """Both halves round by round (search_dk) in either mode, up to the hand-over point (--handover, 7.5 deg by default). --mode=dk
    (default): Dynamic K between halves (the check after every round); --mode=fixed: K from the gold check between the halves at the
    identity poses, kept for every round; --fixed-k=N: K set by hand, no check. The check (kratchet.gold_k0, RELION): real sets with this run's relion_work and the set's stored-pose frame
    (pipelines.real_data.load's start poses), as the K0 of pipelines.real_data; simulated sets with --relion-work=RUN
    (<RUN>/c<c>/relion_average), as the K0 of pipelines.simulated. --subgroup-cut: the within-half cut of the weights (off by
    default). Output <unit>/<half>/<tag>/ (default gs2_fixed | gs2_dk; rounds/ inside), the hand-over arms <unit>/<half>/<tag>_after<step>/,
    K-check files in <unit>/<tag>_kwork/."""
    mode, fixed_k, tag, sname, schedule, hname = settings(args)
    cut = "--subgroup-cut" in sys.argv
    sim = "dataset" in args
    need_check = fixed_k is None
    if sim and need_check and "relion-work" not in args:
        raise UserError("the K check on a simulated set needs --relion-work=RUN (or --fixed-k=N)")
    points = handover_points(schedule)
    with open(logs / f"global-search-{mode}_{name}_{tag}.log", "a", encoding="utf-8") as lf:
        tee = B._Tee(lf, sys.__stdout__)
        with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
            for unit, loader in units:
                if all((naming.arm_dir(out, unit, h, tag) / "final_R.npy").exists() for h in "AB"):
                    done = len(json.load(open(naming.arm_dir(out, unit, "A", tag) / "record.json"))["rounds"])
                    if done != len(schedule):
                        raise UserError(f"{unit}/{tag}: searched before with {done} rounds, this hand-over point needs "
                                        f"{len(schedule)}; give another --tag (or start from its hand-over arm, "
                                        f"--start=stored:{tag}_{hname})")
                    print(f"[{name}/{unit}/{tag}] done before; skipped", flush=True)
                    continue
                if sim:
                    P, mask = loader()
                    rw, Q = (runs.RESULTS_HOME / args["relion-work"] / unit / "relion_average", None) if need_check else (None, None)
                else:
                    P, mask, Q, _man = ra.load(name, args.get("data"))
                    rw = out / name / "relion_work"
                halves = fca.halves(len(P))
                if n_max is not None:
                    halves = {h: i[:n_max] for h, i in halves.items()}
                for h in halves:                                # what these arms are (all made by one search)
                    naming.write_arm_config(naming.arm_dir(out, unit, h, tag), "sfsc-global-search", name, unit, h, tag)
                    for s, _ in points:
                        naming.write_arm_config(naming.arm_dir(out, unit, h, f"{tag}_{s}"), "sfsc-global-search", name, unit, h, f"{tag}_{s}")
                t0 = time.time()
                kc = gold_k_check(P, halves, rw, Q, out / unit / f"{tag}_kwork", log=lambda m: print(m, flush=True)) if need_check else None
                kept = []
                R, tau, info = search_dk(P, mask, halves, kc, schedule=schedule, margin=int(args.get("margin", 3)),
                                         max_shift=float(args.get("max-shift", 6)), log=lambda m: print(m, flush=True),
                                         k_update=(mode == "dk"), fixed_k=fixed_k, subgroup_cut=cut, keep_rounds=kept)
                code = (f"global_search.search_dk (from identity; search_half per round; K: {info['k_rule']}; sub-group cut "
                        f"{'on' if cut else 'off'}; one wedge per set)")
                for h, idx in halves.items():
                    d = naming.arm_dir(out, unit, h, tag)
                    (d / "rounds").mkdir(parents=True, exist_ok=True)
                    for k, rp in enumerate(kept, 1):
                        np.save(d / "rounds" / f"round_{k:02d}_R.npy", rp[h][0])
                        np.save(d / "rounds" / f"round_{k:02d}_tau.npy", rp[h][1])
                    np.save(d / "final_R.npy", R[h])
                    np.save(d / "final_tau.npy", tau[h])
                    np.save(d / "particle_index.npy", idx)
                    np.save(d / "start_R.npy", np.tile(np.eye(3), (len(idx), 1, 1)))
                    oc.dump(d / "record.json", dict(cluster=unit, half=h, method=tag, dataset=name, n=len(idx), wall_minutes=(time.time() - t0) / 60,
                                                    code=code, schedule_name=sname, handover=hname, rounds_run=len(schedule),
                                                    handover_arms=[f"{tag}_{s}" for s, _ in points], **info))
                    for s, rnd in points:          # the hand-over arms: the poses after round rnd, as a stored arm of this run
                        e = naming.arm_dir(out, unit, h, f"{tag}_{s}")
                        np.save(e / "final_R.npy", kept[rnd - 1][h][0])
                        np.save(e / "final_tau.npy", kept[rnd - 1][h][1])
                        np.save(e / "particle_index.npy", idx)
                        np.save(e / "start_R.npy", np.tile(np.eye(3), (len(idx), 1, 1)))
                        oc.dump(e / "record.json", dict(cluster=unit, half=h, method=f"{tag}_{s}", dataset=name, n=len(idx),
                                                        handover_of=tag, after_round=rnd, round=info["rounds"][rnd - 1], mode=info["mode"],
                                                        k_rule=info["k_rule"], subgroup_cut=cut, K0=info["K0"], schedule_name=sname,
                                                        code=f"poses after round {rnd} of {tag} ({code})"))
                print(f"[{name}/{unit}/{tag}] both halves done in {(time.time() - t0) / 60:.1f} min (stopped {hname}); hand-over arms "
                      + ", ".join(f"{tag}_{s} (round {r})" for s, r in points), flush=True)

if __name__ == "__main__":
    main()
