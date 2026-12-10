"""Inputs and helpers shared by tests/gpu/test_gpu_objective.py and tests/gpu/make_reference_values.py.

Everything here uses only what the package had both at commit ea1eec1 (where the stored reference values were made) and now, so
that the generator can run against the old code and the tests against the current code with the same inputs. `trajectory`
gives the run settings as RunSettings (objective.settings, since 11 Dec 2026) when the package has it, else as the module
settings the code had before."""
import os

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

REFERENCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "data", "gpu_reference.npz")

# the removed CPU-rotation objective (objective.fast) against objective.gpu: box, particles, K, seed
CPU_ROTATION_CASE = dict(D=25, n=12, K=10, seed=12)

# reference trajectories: optimise.passes with a fixed K, up to `cap` accepted steps in each of `max_passes` passes, shifts of
# about a voxel so that pass 2 re-centres
TRAJECTORY_CASE = dict(D=41, n=16, seed=21, K=12, cap=10, max_passes=2, shift_sd=1.0)
TRAJECTORIES = {
    "gpu": dict(code="gpu", wvol=False),               # particles held on the GPU
    "stream": dict(code="stream", wvol=False),         # streamed in batches of 5, gradient batches of 3
    "stream_wvol": dict(code="stream", wvol=True),     # the External job's mode: weight volumes, float32 particles on the host
}


def synthetic(D, n, seed, perturb_deg=6.0, shift_sd=0.6):
    """(P, R_true, R_start, tau_start): particles p_i(o) = f(R_i^T o) + noise, so rotating p_i by R_i gives the object f
    (shell_sfsc.rotate_volume pulls: output(o) = input(R (o - c) + c)). f is smooth random noise inside a soft sphere; the noise
    is filtered with sigma 1 voxel; start poses are R_true composed with rotations of perturb_deg about random axes."""
    from sfsc_refine.objective import shell_sfsc as oc
    rng = np.random.default_rng(seed)
    f = gaussian_filter(rng.standard_normal((D,) * 3), 1.6) * oc.soft_sphere(D, 0.6)
    f /= f.std()
    R_true = Rotation.random(n, random_state=seed + 1).as_matrix()
    P = np.empty((n,) + (D,) * 3)
    for i in range(n):
        e = gaussian_filter(rng.standard_normal((D,) * 3), 1.0)
        P[i] = oc.rotate_volume(f, R_true[i].T) + 0.4 * e / e.std()
    dR, _ = oc.random_rotations(rng, n, perturb_deg)
    R_start = np.einsum("nij,njk->nik", R_true, dR)
    tau = rng.normal(0.0, shift_sd, (n, 3))
    return P, R_true, R_start, tau


def ones_mask(D):
    return np.ones((D,) * 3, dtype=np.float32)     # the GPU objectives model the wedge themselves; the mask is not used


def weight_volumes(s, n, seed):
    """Smooth, positive, anisotropic weight volumes on RELION's even box s (index s // 2 is zero frequency), different per
    particle, all well above weps x max inside the shells used, so the counted-voxel set does not change in a difference."""
    rng = np.random.default_rng(seed)
    g = np.arange(s, dtype=np.float64) - s // 2
    Z, Y, X = np.meshgrid(g, g, g, indexing="ij")
    out = []
    for _ in range(n):
        sd = rng.uniform(10, 20, 3)
        w = np.exp(-(Z ** 2 / (2 * sd[0] ** 2) + Y ** 2 / (2 * sd[1] ** 2) + X ** 2 / (2 * sd[2] ** 2)))
        m = gaussian_filter(rng.standard_normal((s,) * 3), 3.0)
        w *= 1.0 + 0.15 * m / m.std()
        out.append(np.clip(w, 0.05, None).astype(np.float32))
    return out


def rel(a, b):
    """max |a - b| / max |b| (relative to the size of the reference)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def pose_diff_deg(R1, R2):
    """Largest angle between corresponding rotations, from the chord: |R1 - R2|_F = 2 sqrt(2) sin(theta / 2). An angle from
    arccos((tr(R1^T R2) - 1) / 2) cannot resolve rotations closer than about 1e-8 rad (arccos(1 - d) ~ sqrt(2 d), so rounding
    of the trace alone gives about 3e-6 deg); the chord form resolves rounding-level differences (about 1e-14 deg)."""
    chord = np.linalg.norm(np.asarray(R1) - np.asarray(R2), axis=(-2, -1)) / np.sqrt(8.0)
    return float(np.degrees(2.0 * np.arcsin(np.clip(chord, 0.0, 1.0))).max())


def trajectory(name, outdir):
    """Reference trajectory `name` (TRAJECTORIES) with the package on the path: optimise.passes on TRAJECTORY_CASE with the
    pipelines' switches (real_data.FAST_VARIANT) and a fixed K, with its run settings (RunSettings; on code without it, the module
    settings, set here and restored after).
    Returns dict(R, tau, accepted per pass, J_start / J_end per pass, J_steps: J at the start and after every accepted step of
    every pass, in order)."""
    import json
    from sfsc_refine.objective import stream as ss
    from sfsc_refine.optimise import passes as tp
    from sfsc_refine.pipelines import real_data
    c, t = TRAJECTORY_CASE, TRAJECTORIES[name]
    P, _, R0, tau0 = synthetic(c["D"], c["n"], c["seed"], shift_sd=c["shift_sd"])
    try:
        from sfsc_refine.objective.settings import RunSettings
    except ImportError:                                  # the package before 11 Dec 2026 (module settings)
        RunSettings = None
    if RunSettings is not None:
        kw = {}
        if t["code"] == "stream":
            kw.update(sbatch=5, gbatch=3)
        if t["wvol"]:
            s = c["D"] - 1
            kw.update(weight_volumes=weight_volumes(s, c["n"], c["seed"] + 1), wscale=s / (s + 1.0), host_float32=True)
            P = P.astype(np.float32)
        R, tau, info = tp.passes(P, ones_mask(c["D"]), R0, tau0, str(outdir), c["K"], cap=c["cap"], max_passes=c["max_passes"],
                                 log=lambda m: None, recenter=True, variant=dict(real_data.FAST_VARIANT), code=t["code"],
                                 settings=RunSettings(**kw))
        return _trajectory_result(R, tau, info, outdir)
    saved = dict(HOST_FLOAT32=tp.HOST_FLOAT32, WVOL=ss.WVOL, WSCALE=ss.WSCALE, SBATCH=ss.SBATCH, GBATCH=ss.GBATCH)
    try:
        if t["code"] == "stream":
            ss.SBATCH, ss.GBATCH = 5, 3
        if t["wvol"]:
            s = c["D"] - 1
            ss.WVOL, ss.WSCALE, tp.HOST_FLOAT32 = weight_volumes(s, c["n"], c["seed"] + 1), s / (s + 1.0), True
            P = P.astype(np.float32)
        R, tau, info = tp.passes(P, ones_mask(c["D"]), R0, tau0, str(outdir), c["K"], cap=c["cap"], max_passes=c["max_passes"],
                                 log=lambda m: None, recenter=True, variant=dict(real_data.FAST_VARIANT), code=t["code"])
    finally:
        tp.HOST_FLOAT32 = saved["HOST_FLOAT32"]
        ss.WVOL, ss.WSCALE, ss.SBATCH, ss.GBATCH = saved["WVOL"], saved["WSCALE"], saved["SBATCH"], saved["GBATCH"]
    return _trajectory_result(R, tau, info, outdir)


def _trajectory_result(R, tau, info, outdir):
    import json
    J = []
    for ps in range(1, len(info) + 1):
        logs = json.load(open(os.path.join(str(outdir), f"pass{ps}", "algorithm_logs.json")))
        J += [logs[k]["valueSFSC"] for k in sorted(logs, key=int)]
    return dict(R=np.asarray(R), tau=np.asarray(tau), accepted=np.array([p["accepted"] for p in info]),
                J_start=np.array([p["J_start"] for p in info]), J_end=np.array([p["J_end"] for p in info]), J_steps=np.array(J))
