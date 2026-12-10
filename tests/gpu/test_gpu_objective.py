"""GPU tests of the SFSC objective, its gradient and the optimiser (objective.gpu, objective.stream, optimise.passes).

Every input is synthetic and made here from fixed seeds (no data files, no RELION, no EMAN2): a smooth random object inside
the box, particles that are rotated copies of it with lightly filtered noise, start poses a few degrees from the true ones and
random shifts. The module is skipped when cupy cannot be imported or no CUDA device is visible.

What is checked, and the tolerance of each (the measured numbers quoted are from the research code's own tests of the same
modules; they are recorded in its maths log and work log):
  1. objective.gpu's J against an independent NumPy evaluation of the definition (CPU rotation by scipy, the wedge weights,
     the per-voxel sums and the per-shell formulas written out here): relative 1e-7. Both work in float64; the wedge weights
     are float32 in both, and a weight that rounds to a neighbouring float32 value moves J by about 1e-8 at most.
  2. objective.gpu against the stored values of the removed CPU-rotation objective (objective.fast at commit ea1eec1: the same
     objective with the particles rotated on the CPU by scipy; tests/data/gpu_reference.npz, made by
     tests/gpu/make_reference_values.py): J, rotation gradient and shift gradient to relative 1e-10 (measured 2e-15 to 4e-14
     when both ran in one process).
  3. objective.gpu's gradient against central finite differences of J at a random point, with the valid-voxel set held fixed
     (the hard gate M >= 2 has no derivative): the shift gradient is exact, relative 1e-5 (measured 6e-9); the rotation
     gradient is by design the derivative of the band-limited rotated volume, not of the spline interpolant, so it agrees
     only approximately (measured 0.7-0.9 % at box 41, about 10 % at box 25, 1.3-2.4 % on real ribosomes): relative 5 % and
     cosine >= 0.95 per particle at box 41. A sign, frame or factor error gives errors of order 100 %.
  4. objective.stream against objective.gpu (stream batches of 5 particles, gradient batches of 3): J and gradients to
     relative 1e-11 (measured 2.7e-15).
  5. objective.stream in weight-volume mode (RunSettings.weight_volumes, the RELION 5 External job's mode) against central
     finite differences:
     shifts relative 1e-5, rotations relative 5 % and cosine >= 0.95 (measured 0.69 % at box 41).
  6. An end-to-end run of optimise.passes (the routine the pipelines call) with code "gpu" and "stream", the pipelines' switches
     (real_data.FAST_VARIANT), two passes with re-centring: finite orthonormal poses and finite shifts; every accepted step
     raises J (the acceptance rule); the first pass accepts at least one step; "gpu" and "stream" give the same poses and
     shifts within 1e-6 deg and 1e-6 voxels (measured identical within 1e-14 over 6 steps).
  7. Repeatability: the same evaluation and gradient twice, and with gradient batches of 1 and 8; and two 6-step runs of
     objective.gpu.run. The GPU adds in an order that can vary (atomic additions in bincount), so the results need not be
     bit-identical: relative 1e-12 for J and gradients, 1e-9 deg and 1e-9 voxels for the poses after 6 steps. The measured
     differences are printed (pytest -s shows them).
  8. Reference trajectories: optimise.passes with a fixed K (gpu, stream, and stream with weight volumes and float32 particles
     on the host, the External job's mode), up to 10 accepted steps in each of 2 passes, against the trajectories stored from
     commit ea1eec1 (tests/data/gpu_reference.npz): the same accepted steps per pass and, on the GPU model that made the stored
     values, J at every accepted step within relative 1e-12 (two runs of the same code on one machine first differ above 1e-12
     at accepted step 39-55 in the package reproduction study, claim pkg-repro-step1-ribo-same-path), poses within 1e-9 deg
     and shifts within 1e-9 voxels; on another GPU model, where the rounding differs, relative 1e-9, 1e-6 deg and 1e-6 voxels.
     This guards the clean-up of the GPU code: any change of what it computes shows here. The stored file also holds the
     difference between two runs at ea1eec1 (printed).
  9. Dynamic K inside a pass: optimise.passes with a ratchet whose first check (accepted step 2) raises K by 3 (no RELION; the
     rest is KRatchet's own code), gpu and stream: the rise is logged at the same step with the same K; the re-scored J
     differs from the step's J (new shells); the streamed run's re-scored J equals the gpu run's (relative 1e-10), and the poses
     agree within 1e-6 deg / voxels. Until 10 Dec 2026 a rise reached objective.gpu's shells only: the streamed run kept the old
     shells and its re-scored J equalled the step's J. Since 11 Dec 2026 the run settings (shells, batch sizes, weight volumes)
     travel with the objective (objective.settings.RunSettings) and a rise calls Objective.set_shells.

Run:  pip install -e ".[gpu,test]"  then  python -m pytest -q tests/gpu   (add -s to see the measured differences).
"""
import json
import math
import os

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    _N_DEVICES = cp.cuda.runtime.getDeviceCount()
except Exception:            # no driver, no device, or CUDA_VISIBLE_DEVICES=""
    _N_DEVICES = 0
if _N_DEVICES < 1:
    pytest.skip("no CUDA device visible", allow_module_level=True)

from scipy.spatial.transform import Rotation                         # noqa: E402

from sfsc_refine.geometry import interp_rotation as ir              # noqa: E402
from sfsc_refine.geometry import wedge_masks as mm                  # noqa: E402
from sfsc_refine.objective import gpu as sg                         # noqa: E402
from sfsc_refine.objective import shell_sfsc as oc                  # noqa: E402
from sfsc_refine.objective import stream as ss                      # noqa: E402
from sfsc_refine.optimise import passes as tp                       # noqa: E402
from sfsc_refine.optimise import trans_align as ta                  # noqa: E402
from sfsc_refine.pipelines import real_data                         # noqa: E402

from gpu_inputs import (REFERENCE, CPU_ROTATION_CASE, TRAJECTORIES, ones_mask, pose_diff_deg, rel,  # noqa: E402
                        synthetic, trajectory, weight_volumes)

ROT_EPS = math.radians(0.02)        # central-difference step of a rotation (radians)
SHIFT_EPS = 1e-4                    # central-difference step of a shift (voxels)


# ---------------------------------------------------------------------------------------------------------------------------
# synthetic inputs
# ---------------------------------------------------------------------------------------------------------------------------
def right_perturb(R, i, w):
    """R with particle i moved by the right perturbation R_i exp(w)."""
    Rk = R.copy()
    Rk[i] = R[i] @ Rotation.from_rotvec(w).as_matrix()
    return Rk


@pytest.fixture
def shells():
    """RunSettings on shells 1..K (as optimise.passes.run_pass gives each pass), with any other settings as keywords."""
    from sfsc_refine.objective.settings import RunSettings
    return lambda K, **kw: RunSettings(shells=(1, K + 1), **kw)


# ---------------------------------------------------------------------------------------------------------------------------
# an independent evaluation of the definition, on the CPU
# ---------------------------------------------------------------------------------------------------------------------------
def soft_wedge_numpy(D, R, h=1.0):
    """The soft wedge weight of geometry.wedge_masks ('soft'), from its definition: with q = R xi (xi the fftshifted integer
    frequencies), the arc distance d = rho (atan2(|q_0|, |q_2|) - theta) to the wedge boundary in the (q_0, q_2) plane,
    t = clip((d + h) / 2h, 0, 1), weight (1 + cos(pi t)) / 2 inside |q| <= R_MAX; float32."""
    g = np.arange(D, dtype=np.float64) - D // 2
    Z, Y, X = np.meshgrid(g, g, g, indexing="ij")
    q = np.asarray(R, dtype=np.float64) @ np.stack([Z.ravel(), Y.ravel(), X.ravel()])
    a0, a2 = np.abs(q[0]), np.abs(q[2])
    d = np.sqrt(a0 * a0 + a2 * a2) * (np.arctan2(a0, a2) - math.radians(mm.DEFAULT_HALF_ANGLE_DEG))
    t = np.clip((d + h) / (2 * h), 0, 1)
    w = (0.5 + 0.5 * np.cos(np.pi * t)) * (np.sqrt((q * q).sum(0)) <= mm.R_MAX)
    return w.reshape((D,) * 3).astype(np.float32)


def sfsc_numpy(P, R, tau, K):
    """J = sum_{r=1..K} zeta_r for particles P at poses R and shifts tau, by the definition (objective.gpu docstring):
    u_i = S p_i (S the soft sphere), v_i(o) = u_i(R_i o) by the os2o3 rotation (scipy), F_i = FFT(S v_i) exp(-2 pi i xi.tau_i/D),
    S_v = sum w F, P = sum w |F|^2, M = sum w per voxel; on voxels with M >= 2: A_r = sum |S_v|^2 / M,
    B_r = sum (P - |S_v|^2 / M) / (M - 1); eta = A / B, zeta = eta / (2 + eta). Returns (J, zeta)."""
    n, D = len(P), P.shape[-1]
    sph = oc.soft_sphere(D, sg.SPHERE_FRAC)
    V = ir.Rotator(P, "os2o3", pre_sphere=sph, njobs=4).rotate_all(R)
    W = np.stack([soft_wedge_numpy(D, r) for r in R]).astype(np.float64)
    g = np.arange(D, dtype=np.float64) - D // 2
    xi = np.stack(np.meshgrid(g, g, g, indexing="ij"))
    F = np.fft.fftshift(np.fft.fftn(V * sph[None], axes=(1, 2, 3)), axes=(1, 2, 3))
    F *= np.exp((-2j * np.pi / D) * np.einsum("ba,axyz->bxyz", np.asarray(tau, dtype=np.float64), xi))
    Sv, Pw, Ms = (W * F).sum(0), (W * np.abs(F) ** 2).sum(0), W.sum(0)
    rad = np.sqrt((xi ** 2).sum(0).astype(np.float32))          # float32 radius and |rad - r| <= 0.5, as ShellSFSC
    n_sh = D // 2 + 1
    idx = np.full((D,) * 3, -1)
    for r in range(n_sh):
        idx[np.abs(rad - r) <= 0.5] = r
    ok = (Ms >= 2) & (idx >= 0)
    a = np.abs(Sv[ok]) ** 2 / Ms[ok]
    b = (Pw[ok] - a) / (Ms[ok] - 1)
    A = np.bincount(idx[ok], weights=a, minlength=n_sh)
    B = np.bincount(idx[ok], weights=b, minlength=n_sh)
    eta = np.where(B > 0, A / np.where(B > 0, B, 1.0), 0.0)
    zeta = eta / (2 + eta)
    return float(zeta[1:K + 1].sum()), zeta


# ---------------------------------------------------------------------------------------------------------------------------
# 1, 2: the value against the definition and against the CPU-rotation objective
# ---------------------------------------------------------------------------------------------------------------------------
def test_gpu_value_matches_numpy_definition(shells):
    """objective.gpu's J and per-shell zeta equal an independent NumPy evaluation (rotation by scipy on the CPU)."""
    D, n, K = 25, 12, 10
    rs = shells(K)
    P, _, R, tau = synthetic(D, n, 11)
    obj = sg.Objective(P, ones_mask(D), grad_fields="rotated", settings=rs)
    assert obj.W.h == 1.0                        # the soft-wedge half width soft_wedge_numpy assumes
    J, st = obj.evaluate(R, tau=tau)
    Jn, zn = sfsc_numpy(P, R, tau, K)
    print(f"\n[value] J gpu {J:.12f}, numpy {Jn:.12f}, relative difference {abs(J - Jn) / abs(Jn):.2e}; "
          f"zeta max difference {np.max(np.abs(st['zeta'] - zn)):.2e}")
    assert J > 0.1                               # a non-trivial objective (the particles share the object)
    assert abs(J - Jn) <= 1e-7 * abs(Jn)
    assert np.max(np.abs(np.asarray(st["zeta"])[1:K + 1] - zn[1:K + 1])) <= 1e-7


def reference():
    assert os.path.exists(REFERENCE), (f"{REFERENCE} is missing: make it with tests/gpu/make_reference_values.py (its docstring "
                                       "says how)")
    return np.load(REFERENCE)


def test_gpu_matches_cpu_rotation_values(shells):
    """objective.gpu (rotation on the GPU) and the removed CPU-rotation objective (objective.fast at ea1eec1, rotation on the CPU
    by scipy; stored values) give the same J, rotation gradient and shift gradient: the GPU rotator is meant to repeat the CPU
    rotator's arithmetic."""
    c = CPU_ROTATION_CASE
    rs = shells(c["K"])
    P, _, R, tau = synthetic(c["D"], c["n"], c["seed"])
    ref = reference()
    assert np.array_equal(R, ref["case_R"]) and np.array_equal(tau, ref["case_tau"]), "the synthetic inputs changed"
    assert rel(P.sum(), ref["case_P_sum"]) <= 1e-12 and rel((P ** 2).sum(), ref["case_P_sumsq"]) <= 1e-12, "the particles changed"
    og = sg.Objective(P, ones_mask(c["D"]), grad_fields="rotated", settings=rs)
    Jg, stg = og.evaluate(R, tau=tau)
    gg, tg = og.gradient(R, stg, tau)
    e = dict(J=abs(Jg - float(ref["cpu_rotation_J"])) / abs(float(ref["cpu_rotation_J"])), rot=rel(gg, ref["cpu_rotation_grad_rot"]),
             shift=rel(tg, ref["cpu_rotation_grad_shift"]))
    e_then = dict(J=abs(Jg - float(ref["gpu_J"])) / abs(float(ref["gpu_J"])), rot=rel(gg, ref["gpu_grad_rot"]),
                  shift=rel(tg, ref["gpu_grad_shift"]))
    print(f"\n[gpu vs cpu rotation (stored)] relative differences {e}; [gpu vs gpu at {json.loads(str(ref['meta']))['commit'][:7]}] {e_then}")
    assert e["J"] <= 1e-10 and e["rot"] <= 1e-10 and e["shift"] <= 1e-10
    assert e_then["J"] <= 1e-12 and e_then["rot"] <= 1e-12 and e_then["shift"] <= 1e-12


# ---------------------------------------------------------------------------------------------------------------------------
# 3, 5: gradients against central finite differences
# ---------------------------------------------------------------------------------------------------------------------------
def finite_differences(J_of, R, tau, idx):
    """Central differences of J_of(R, tau) for the particles idx: rotations by right perturbations of +-ROT_EPS about each body
    axis, shifts by +-SHIFT_EPS voxels along each array axis."""
    fr, ft = np.zeros((len(idx), 3)), np.zeros((len(idx), 3))
    for j, i in enumerate(idx):
        for k in range(3):
            w = np.zeros(3); w[k] = ROT_EPS
            fr[j, k] = (J_of(right_perturb(R, i, w), tau) - J_of(right_perturb(R, i, -w), tau)) / (2 * ROT_EPS)
            tp_, tm_ = tau.copy(), tau.copy()
            tp_[i, k] += SHIFT_EPS
            tm_[i, k] -= SHIFT_EPS
            ft[j, k] = (J_of(R, tp_) - J_of(R, tm_)) / (2 * SHIFT_EPS)
    return fr, ft


def check_against_fd(label, g_rot, g_t, fr, ft):
    err_r = float(np.linalg.norm(g_rot - fr) / np.linalg.norm(fr))
    err_t = float(np.linalg.norm(g_t - ft) / np.linalg.norm(ft))
    cos = [float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))) for a, b in zip(g_rot, fr)]
    ratio = float(np.linalg.norm(g_rot) / np.linalg.norm(fr))
    print(f"\n[{label}] rotation: relative error {err_r:.4f}, length ratio {ratio:.4f}, cosines {np.round(cos, 5).tolist()}; "
          f"shift: relative error {err_t:.2e}")
    assert err_t <= 1e-5, "shift gradient"
    assert err_r <= 0.05 and min(cos) >= 0.95, "rotation gradient"


def test_gpu_gradient_against_finite_differences(shells):
    """objective.gpu's rotation and shift gradients against central differences of its own J (valid voxels held fixed)."""
    D, n, K = 41, 8, 14
    rs = shells(K)
    P, _, R, tau = synthetic(D, n, 13)
    obj = sg.Objective(P, ones_mask(D), grad_fields="rotated", settings=rs)
    _, st = obj.evaluate(R, tau=tau)
    g_rot, g_t = obj.gradient(R, st, tau)
    ok = (st["res"]["mask_sum"] >= 2) & (obj.S.shell_idx >= 0)
    idx = [0, 3, 5, 7]
    fr, ft = finite_differences(lambda R_, t_: obj.evaluate(R_, ok_fixed=ok, tau=t_)[0], R, tau, idx)
    check_against_fd("gpu finite differences", g_rot[idx], g_t[idx], fr, ft)


def test_stream_weight_volume_gradient_against_finite_differences(shells):
    """objective.stream with per-particle weight volumes (RunSettings.weight_volumes; RELION 5 pseudo-subtomograms, the External
    job's mode): the
    rotation gradient (including the weight volume's rotation, a central difference of its interpolant) and the shift gradient
    against central differences of J."""
    D, n, K = 41, 8, 14
    s = D - 1
    P, _, R, tau = synthetic(D, n, 14)
    rs = shells(K, weight_volumes=weight_volumes(s, n, 15), wscale=s / (s + 1.0), sbatch=5, gbatch=3)
    obj = ss.Objective(P, ones_mask(D), grad_fields="rotated", settings=rs)
    assert obj.vol
    J0, st = obj.evaluate(R, tau=tau)
    assert np.isfinite(J0) and J0 > 0
    g_rot, g_t = obj.gradient(R, st, tau)
    idx = [0, 3, 5, 7]
    fr, ft = finite_differences(lambda R_, t_: obj.evaluate(R_, tau=t_)[0], R, tau, idx)
    check_against_fd("stream weight volumes, finite differences", g_rot[idx], g_t[idx], fr, ft)


# ---------------------------------------------------------------------------------------------------------------------------
# 4: the streamed objective against the GPU-resident one
# ---------------------------------------------------------------------------------------------------------------------------
def test_stream_matches_gpu(shells):
    """objective.stream (particles streamed through the GPU in batches) gives the same J and gradients as objective.gpu (all
    particles resident); 13 particles in stream batches of 5 and gradient batches of 3, so batch edges are crossed."""
    D, n, K = 25, 13, 10
    P, _, R, tau = synthetic(D, n, 16)
    og = sg.Objective(P, ones_mask(D), grad_fields="rotated", settings=shells(K))
    os_ = ss.Objective(P, ones_mask(D), grad_fields="rotated", settings=shells(K, sbatch=5, gbatch=3))
    assert not os_.vol
    Jg, stg = og.evaluate(R, tau=tau)
    Js, sts = os_.evaluate(R, tau=tau)
    gg, tg = og.gradient(R, stg, tau)
    gs, ts = os_.gradient(R, sts, tau)
    e = dict(J=abs(Jg - Js) / abs(Jg), rot=rel(gs, gg), shift=rel(ts, tg))
    print(f"\n[stream vs gpu] relative differences {e}")
    assert e["J"] <= 1e-11 and e["rot"] <= 1e-11 and e["shift"] <= 1e-11


def test_every_planner_setting_gives_the_same_numbers(shells):
    """Every batch and cache the planner (sfsc_refine.plan) can choose, on one small set: within one objective J and gradients
    agree to the GPU's run-to-run noise (relative 1e-13; the summation order is fixed by the sums' batch of 5, and each
    particle's gradient is computed on its own), and between objective.gpu and objective.stream within 1e-14 relative (the
    28 Nov 2026 measurement: J 1.5e-16, gradients 5e-16). 13 particles, so batch edges are crossed; a coefficient cache of a
    few particles (made at the first rotation, reused at the gradient)."""
    from sfsc_refine import plan as pl
    D, n, K = 25, 13, 10
    P, _, R, tau = synthetic(D, n, 21)
    per_gib = 8 * (2 * D) ** 3 / 2 ** 30                         # one particle's coefficients
    settings = dict(gpu=[dict(gbatch=g) for g in pl.GRAD_BATCHES],
                    stream=[dict(sbatch=sb, gbatch=gb, cache_gb=0.0) for sb in (40, 15, 5) for gb in (8, 2, 1)]
                    + [dict(sbatch=10, gbatch=4, cache_gb=4.5 * per_gib), dict(sbatch=40, gbatch=8, cache_gb=20 * per_gib)])
    out = {}
    for code, mod in (("gpu", sg), ("stream", ss)):
        for kw in settings[code]:
            o = mod.Objective(P, ones_mask(D), settings=shells(K, **kw))
            J, st = o.evaluate(R, tau=tau)
            g, t = o.gradient(R, st, tau)
            out.setdefault(code, []).append((kw, J, g, t))
            del o, st
            cp.get_default_memory_pool().free_all_blocks()
    worst = {}
    for code, rows in out.items():
        _, J0, g0, t0 = rows[0]
        for kw, J, g, t in rows[1:]:
            e = max(abs(J - J0) / abs(J0), rel(g, g0), rel(t, t0))
            worst[code] = max(worst.get(code, 0.0), e)
            assert e <= 1e-13, (code, kw, e)
    _, Jg, gg, tg = out["gpu"][0]
    across = max(max(abs(J - Jg) / abs(Jg), rel(g, gg), rel(t, tg)) for _, J, g, t in out["stream"])
    print(f"\n[planner settings] {len(settings['gpu'])} gpu, {len(settings['stream'])} stream; largest relative difference within "
          f"gpu {worst['gpu']:.1e}, within stream {worst['stream']:.1e}, stream vs gpu {across:.1e}")
    assert across <= 1e-14


# ---------------------------------------------------------------------------------------------------------------------------
# 6: end-to-end, the routine the pipelines call
# ---------------------------------------------------------------------------------------------------------------------------
def run_passes(code, outdir, P, R0, tau0, K):
    return tp.passes(P, ones_mask(P.shape[-1]), R0, tau0, outdir, K, cap=8, max_passes=2, log=lambda m: None, recenter=True,
                     variant=dict(real_data.FAST_VARIANT), code=code)


def test_passes_end_to_end_gpu_and_stream(tmp_path):
    """optimise.passes with code "gpu" and "stream" (at most 8 accepted steps per pass, two passes with whole-voxel
    re-centring), with the pipelines' switches: the poses stay rotations, the shifts are finite, every accepted step raises J,
    and both codes give the same result."""
    D, n, K = 25, 16, 8
    P, _, R0, tau0 = synthetic(D, n, 17, shift_sd=1.0)            # shifts of about a voxel, so that pass 2 re-centres
    out = {}
    for code in ("gpu", "stream"):
        R, tau, info = run_passes(code, tmp_path / code, P, R0, tau0, K)
        assert R.shape == (n, 3, 3) and np.all(np.isfinite(R)) and np.all(np.isfinite(tau))
        assert np.allclose(np.einsum("nji,njk->nik", R, R), np.eye(3), atol=1e-9)
        assert np.allclose(np.linalg.det(R), 1.0, atol=1e-9)
        assert 1 <= len(info) <= 2
        assert info[0]["accepted"] >= 1 and info[0]["J_end"] > info[0]["J_start"]
        for ps in info:
            assert ps["J_end"] >= ps["J_start"]
        logs = json.load(open(tmp_path / code / "pass1" / "algorithm_logs.json"))
        J = [logs[k]["valueSFSC"] for k in sorted(logs, key=int)]
        assert all(b > a for a, b in zip(J, J[1:])), "an accepted step lowered J"
        out[code] = (R, tau, info)
        print(f"\n[passes {code}] " + "; ".join(f"pass {p['pass_']}: J {p['J_start']:.5f} -> {p['J_end']:.5f}, "
                                                 f"{p['accepted']} accepted, {p['n_recentred']} re-centred" for p in info))
    (Rg, tg, ig), (Rs, ts_, is_) = out["gpu"], out["stream"]
    dR, dt = pose_diff_deg(Rg, Rs), float(np.abs(tg - ts_).max())
    print(f"[passes gpu vs stream] poses {dR:.2e} deg, shifts {dt:.2e} voxels")
    assert [p["accepted"] for p in ig] == [p["accepted"] for p in is_]
    assert dR <= 1e-6 and dt <= 1e-6


class RiseOnce:
    """Dynamic K without RELION for test 9: KRatchet's own check / apply / state, with measure() replaced: the first check
    returns K + rise, every later one the current K."""

    def __new__(cls, K0, every, rise):
        from sfsc_refine.k_selection import kratchet as krm
        kr = object.__new__(krm.KRatchet)
        kr.every, kr.K, kr.seq, kr.history, kr.where, kr.H_reg, kr.Dacc = int(every), int(K0), 0, [], (0, 0), None, None
        kr.turn = kr.gpu_release = kr.gpu_rebuild = kr.objective = None
        kr.restart_best, kr.snaps, kr.xs, kr.restarts = False, {}, {}, []
        kr.log = lambda m: None

        def measure(R, tau_total):
            K_new = kr.K + (int(rise) if kr.seq == 0 else 0)
            j = np.arange(20)
            return K_new, K_new, j, np.where(j <= K_new, 0.9, 0.0), {}, 0.0
        kr.measure = measure
        return kr


def test_k_rise_inside_a_pass_reaches_the_objective(tmp_path):
    """Test 9 (module docstring): a rise of K inside a pass changes the shells of the objective that runs, gpu and stream."""
    D, n, K0, rise = 25, 16, 6, 3
    P, _, R0, tau0 = synthetic(D, n, 17, shift_sd=0.3)
    out = {}
    for code in ("gpu", "stream"):
        kr = RiseOnce(K0, every=2, rise=rise)
        R, tau, info = tp.passes(P, ones_mask(D), R0, tau0, tmp_path / code, K0, cap=8, max_passes=1, log=lambda m: None,
                                 recenter=False, variant=dict(real_data.FAST_VARIANT), code=code, k_update=kr)
        logs = json.load(open(tmp_path / code / "pass1" / "algorithm_logs.json"))
        risen = [k for k in sorted(logs, key=int) if "J_after_K_change" in logs[k]]
        assert risen, f"{code}: no rise was logged"
        e = logs[risen[0]]
        print(f"\n[K rise {code}] step {risen[0]}: K {e['K']}, J {e['J_1_K']:.10f} -> {e['J_after_K_change']:.10f}")
        assert e["K"] == K0 + rise and kr.K == K0 + rise
        assert abs(e["J_after_K_change"] - e["J_1_K"]) > 1e-6, f"{code}: J unchanged at the rise (old shells kept)"
        out[code] = (risen[0], e, R, tau)
    (kg, eg, Rg, tg), (ks, es, Rs, ts_) = out["gpu"], out["stream"]
    assert kg == ks
    assert rel(es["J_after_K_change"], eg["J_after_K_change"]) <= 1e-10
    assert pose_diff_deg(Rg, Rs) <= 1e-6 and float(np.abs(tg - ts_).max()) <= 1e-6


# ---------------------------------------------------------------------------------------------------------------------------
# 7: repeatability
# ---------------------------------------------------------------------------------------------------------------------------
def test_gpu_repeatability(shells, tmp_path):
    """The same evaluation and gradient twice, gradient batches of 1 and of 8, and two 6-step runs of objective.gpu.run from
    the same start: equal within the bounds in the module docstring (the GPU's addition order may vary)."""
    D, n, K = 25, 12, 10
    rs = shells(K)
    P, _, R, tau = synthetic(D, n, 18)
    obj = sg.Objective(P, ones_mask(D), grad_fields="rotated", settings=rs)
    J1, st1 = obj.evaluate(R, tau=tau)
    J2, st2 = obj.evaluate(R, tau=tau)
    g1, t1 = obj.gradient(R, st1, tau)
    g2, t2 = obj.gradient(R, st2, tau)
    obj.gbatch = 1
    g3, t3 = obj.gradient(R, st1, tau)
    e = dict(J=abs(J1 - J2) / abs(J1), rot=rel(g2, g1), shift=rel(t2, t1), rot_batch1=rel(g3, g1), shift_batch1=rel(t3, t1))
    print(f"\n[repeat] relative differences {e} (0 means bit-identical)")
    assert all(x <= 1e-12 for x in e.values())

    variant = dict(ta.BUGS, translation=True, **real_data.FAST_VARIANT)
    runs = []
    for r in range(2):
        d = tmp_path / f"run{r}"
        d.mkdir()
        runs.append(sg.run(P, ones_mask(D), R, str(d), maxIter=6, log=lambda m: None, variant=variant, tau_start=tau,
                           return_tau=True, settings=rs))
    (Ra, va, _, ka, ta_), (Rb, vb, _, kb, tb) = runs
    dR, dt = pose_diff_deg(Ra, Rb), float(np.abs(ta_ - tb).max())
    print(f"[repeat] two 6-step runs: {ka} and {kb} accepted; poses {dR:.2e} deg, shifts {dt:.2e} voxels; "
          f"J {max(va):.6f} and {max(vb):.6f}")
    assert ka == kb >= 1
    assert dR <= 1e-9 and dt <= 1e-9


# ---------------------------------------------------------------------------------------------------------------------------
# 8: reference trajectories
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(TRAJECTORIES))
def test_reference_trajectory(name, tmp_path):
    """optimise.passes with a fixed K against the trajectory stored from commit ea1eec1 (module docstring, item 8)."""
    ref = reference()
    got = trajectory(name, tmp_path)
    want = {k: ref[f"traj_{name}_{k}"] for k in got}
    meta = json.loads(str(ref["meta"]))
    same_gpu = cp.cuda.runtime.getDeviceProperties(0)["name"].decode() == meta["gpu"]
    tol = dict(pose_deg=1e-9, shift_vox=1e-9, J_rel=1e-12) if same_gpu else dict(pose_deg=1e-6, shift_vox=1e-6, J_rel=1e-9)
    d = dict(pose_deg=pose_diff_deg(got["R"], want["R"]), shift_vox=float(np.abs(got["tau"] - want["tau"]).max()),
             J_rel=rel(got["J_steps"], want["J_steps"]) if len(got["J_steps"]) == len(want["J_steps"]) else float("inf"))
    noise = {k: float(ref[f"noise_{name}_{k}"]) for k in d}
    print(f"\n[trajectory {name}] accepted {got['accepted'].tolist()} (stored {want['accepted'].tolist()}); differences {d}; "
          f"two runs at {meta['commit'][:7]} on {meta['gpu']} differed by {noise}"
          + ("" if same_gpu else f"; another GPU model here, so the looser bounds {tol}"))
    assert np.array_equal(got["accepted"], want["accepted"])
    assert all(d[k] <= tol[k] for k in tol), (d, tol)
