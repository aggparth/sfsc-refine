#!/usr/bin/env python3
"""Calibrates the planner's memory model (sfsc_refine.plan, module docstring) on this GPU and writes
src/sfsc_refine/memory_calibration.json.

Each measurement is the peak of CuPy's memory pool (the largest used bytes right after any allocation) over one pass of 3
accepted steps (optimise.passes.run_pass: the pipelines' switches, shifts on, shells 1-K) on synthetic particles
(tests/gpu/gpu_inputs.synthetic), for a grid of boxes, particle counts and batches. Before each measurement the pool is emptied
and CuPy's cuFFT plan cache cleared (the plans' work areas come from the pool: cached plans of earlier measurements would sit in
the baseline, so a measurement would depend on the ones before it). Per voxel of the box (V = D^3):
  gpu       peak / V = GPU_PARTICLE n + GPU_GBATCH gbatch + GPU_FIXED          (non-negative least squares)
  stream    the largest of three steps of a pass, which do not hold their arrays at the same time, plus cuFFT's work memory
            (measured 10 Dec 2026; a sum of the batch terms was off by -15..+8 %):
            peak = V max(STREAM_FLOOR, STREAM_EVAL_FIXED + STREAM_EVAL_SBATCH sbatch, STREAM_GRAD_FIXED + STREAM_GRAD_GBATCH
            gbatch) + W_D        (no coefficient cache)
            W_D: cuFFT's work area for the box, a constant per box (0 at box 25; at box 41, 128 bytes per voxel, one complex128
            array on the 2x grid, 16 x 8: the transforms on the 2x grid of a prime box), fitted per box, 0 for the smallest.
            Least squares on the relative error; then the planner's form (plan.footprint: W_D counted as FFT_WORK x V for every
            box, an upper bound) is lifted by the one factor (>= 1) on the max(...) that puts no measurement above it
  stream with weight volumes (RELION's box s = D - 1): the same grid, form and fit with its own coefficients STREAM_WVOL_...
            (the weight-volume gradient holds other arrays than the plain one, fewer per batched particle)
  COEF      a run with a coefficient cache of CACHE_PARTICLES particles: the excess over the run without / (cached V); the
            counted value is 64 (float64 on the 2x grid); stored as COEF_measured for the record, the planner keeps the count
CONTEXT_GB: GPU memory in use (nvidia-smi) at the end, less before CuPy started, less what CuPy's pool still holds: the CUDA
context and the cuBLAS / cuFFT handles. On WSL2 nvidia-smi counts the whole GPU, so nothing else may start or stop meanwhile.
The file keeps every measurement, the fits, the streamed fits' factors and their relative errors on the grid (min, max).

Run with the GPU otherwise idle, from the repository root (minutes; not yet timed):
    PYTHONPATH=src python tests/gpu/calibrate_memory.py
Measure again after any change to objective.gpu or objective.stream that allocates differently.
"""
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_inputs as gi                                     # noqa: E402

GPU_GRID = [(D, n, g) for D in (25, 41) for n in (8, 16, 32) for g in (2, 8)]
STREAM_GRID = [(D, 40, s, g) for D in (25, 41) for s in (5, 10, 20, 40) for g in (1, 4, 8)]   # evaluation batches up to the
WVOL_GRID = STREAM_GRID                                                                     # planner's largest, 40
CACHE_CASE, CACHE_PARTICLES = (41, 40, 10, 4), 20
STEPS = 3


def nvidia_smi_used_gb():
    from sfsc_refine import machine
    smi = machine.find_nvidia_smi()
    if not smi:
        return None
    dev = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
    r = subprocess.run([smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", dev], capture_output=True, text=True)
    return float(r.stdout.strip().splitlines()[0]) / 1024 if r.returncode == 0 and r.stdout.strip() else None


class PeakPool:
    """CuPy's default memory pool, recording the largest used bytes after each allocation."""

    def __init__(self, cp):
        self.cp, self.pool, self.peak = cp, cp.get_default_memory_pool(), 0
        cp.cuda.set_allocator(self.malloc)

    def close(self):
        """Back to the pool's own allocator."""
        self.cp.cuda.set_allocator(self.pool.malloc)

    def malloc(self, size):
        p = self.pool.malloc(size)
        self.peak = max(self.peak, self.pool.used_bytes())
        return p

    def reset(self):
        import gc
        gc.collect()
        self.cp.fft.config.get_plan_cache().clear()          # cached plans hold work areas from the pool
        self.pool.free_all_blocks()
        self.peak = self.pool.used_bytes()


def measure(peak, code, D, n, gbatch, sbatch=40, wvol=False, cache_particles=0):
    """Peak pool bytes (above what was in use before) over one pass of STEPS accepted steps on the objective `code`."""
    from sfsc_refine.objective import gpu as sg
    from sfsc_refine.objective import stream as ss
    from sfsc_refine.optimise import passes as tp
    from sfsc_refine.pipelines import real_data
    P, _, R, tau = gi.synthetic(D, n, 31)
    K = D // 2 - 2
    mod = sg if code == "gpu" else ss
    saved = dict(GBATCH=mod.GBATCH, SBATCH=ss.SBATCH, WVOL=ss.WVOL, WSCALE=ss.WSCALE, CACHE_GB=ss.CACHE_GB)
    try:
        mod.GBATCH = gbatch
        if code == "stream":
            ss.SBATCH = sbatch
            ss.CACHE_GB = cache_particles * 8 * (2 * D) ** 3 / 2 ** 30
            if wvol:
                s = D - 1
                ss.WVOL, ss.WSCALE = gi.weight_volumes(s, n, 32), s / (s + 1.0)
        with tempfile.TemporaryDirectory(prefix="calib_") as d:
            peak.reset()
            base = peak.peak
            tp.run_pass(P, gi.ones_mask(D), R, tau, d, K, STEPS, dict(real_data.FAST_VARIANT), code, log=lambda m: None)
            used = peak.peak - base
    finally:
        mod.GBATCH = saved["GBATCH"]
        ss.SBATCH, ss.WVOL, ss.WSCALE, ss.CACHE_GB = saved["SBATCH"], saved["WVOL"], saved["WSCALE"], saved["CACHE_GB"]
    peak.reset()
    return used


def fit_largest_step(rows, fft_work):
    """(FLOOR, EVAL_FIXED, EVAL_SBATCH, GRAD_FIXED, GRAD_GBATCH), the factor, the (min, max) relative error of the planner's
    form on the grid, and W_D / V per box (bytes per voxel). Fit: peak = V max(F, E0 + E1 sbatch, G0 + G1 gbatch) + W_D, least
    squares on the relative error, non-negative, the better of two starts, W_D free for every box but the smallest (0). The
    planner's form is V (factor max(...) + fft_work); the factor (>= 1) is the smallest that puts no measurement above it."""
    from scipy.optimize import least_squares
    sb = np.array([r["sbatch"] for r in rows], dtype=float)
    gb = np.array([r["gbatch"] for r in rows], dtype=float)
    D = np.array([r["D"] for r in rows], dtype=float)
    y = np.array([r["peak_bytes"] for r in rows], dtype=float)
    boxes = sorted(set(D.tolist()))[1:]
    one = lambda q: np.maximum(q[0], np.maximum(q[1] + q[2] * sb, q[3] + q[4] * gb))
    f = lambda q: D ** 3 * one(q) + sum(q[5 + i] * (D == b) for i, b in enumerate(boxes))
    starts = ([800.0, 500.0, 15.0, 400.0, 250.0] + [8e6] * len(boxes), [700.0, 600.0, 10.0, 300.0, 300.0] + [0.0] * len(boxes))
    best = min((least_squares(lambda q: (f(q) - y) / y, x0=x0, bounds=(0, np.inf)) for x0 in starts), key=lambda r: r.cost)
    q = best.x
    factor = max(1.0, float(np.max((y / D ** 3 - fft_work) / one(q))))
    est = D ** 3 * (factor * one(q) + fft_work)
    e = (est - y) / y
    work = {int(min(D)): 0.0, **{int(b): float(q[5 + i] / b ** 3) for i, b in enumerate(boxes)}}
    return q[:5] * factor, factor, (float(e.min()), float(e.max())), work


def main():
    from scipy.optimize import nnls
    t0 = time.time()
    before = nvidia_smi_used_gb()
    import cupy as cp
    peak = PeakPool(cp)
    rows = dict(gpu=[], stream=[], wvol=[], cache=[])
    for D, n, g in GPU_GRID:
        b = measure(peak, "gpu", D, n, g)
        rows["gpu"].append(dict(D=D, n=n, gbatch=g, peak_bytes=b))
        print(f"[gpu] D {D}, n {n}, gbatch {g}: {b / 2 ** 20:.1f} MiB", flush=True)
    for D, n, s, g in STREAM_GRID:
        b = measure(peak, "stream", D, n, g, s)
        rows["stream"].append(dict(D=D, n=n, sbatch=s, gbatch=g, peak_bytes=b))
        print(f"[stream] D {D}, n {n}, sbatch {s}, gbatch {g}: {b / 2 ** 20:.1f} MiB", flush=True)
    for D, n, s, g in WVOL_GRID:
        b = measure(peak, "stream", D, n, g, s, wvol=True)
        rows["wvol"].append(dict(D=D, n=n, sbatch=s, gbatch=g, peak_bytes=b))
        print(f"[stream, weight volumes] D {D}, n {n}, sbatch {s}, gbatch {g}: {b / 2 ** 20:.1f} MiB", flush=True)
    D, n, s, g = CACHE_CASE
    for c in (0, CACHE_PARTICLES):
        b = measure(peak, "stream", D, n, g, s, cache_particles=c)
        rows["cache"].append(dict(D=D, n=n, sbatch=s, gbatch=g, cached=c, peak_bytes=b))
        print(f"[stream, cache {c}] D {D}, n {n}, sbatch {s}, gbatch {g}: {b / 2 ** 20:.1f} MiB", flush=True)
    peak.reset()
    after = nvidia_smi_used_gb()
    context = None if before is None or after is None else max(0.0, after - before - peak.pool.total_bytes() / 2 ** 30)

    A = np.array([[r["n"], r["gbatch"], 1.0] for r in rows["gpu"]])
    y = np.array([r["peak_bytes"] / r["D"] ** 3 for r in rows["gpu"]])
    cg, _ = nnls(A, y)
    from sfsc_refine import plan as pl
    fft_work = pl.COUNTED["FFT_WORK"]
    cs, fs, es, ws = fit_largest_step(rows["stream"], fft_work)
    cw, fw, ew, ww = fit_largest_step(rows["wvol"], fft_work)
    c0, c1 = rows["cache"]
    coef = (c1["peak_bytes"] - c0["peak_bytes"]) / (CACHE_PARTICLES * c1["D"] ** 3)
    fit = dict(GPU_PARTICLE=cg[0], GPU_GBATCH=cg[1], GPU_FIXED=cg[2])
    for k, c in (("STREAM_", cs), ("STREAM_WVOL_", cw)):
        fit.update({k + "FLOOR": c[0], k + "EVAL_FIXED": c[1], k + "EVAL_SBATCH": c[2], k + "GRAD_FIXED": c[3],
                    k + "GRAD_GBATCH": c[4]})
    if context is not None:
        fit["CONTEXT_GB"] = context
    err = dict(gpu=float(np.max(np.abs(A @ cg - y) / y)))
    rel = dict(fft_work_counted=fft_work,
               stream=dict(factor=round(fs, 4), min=round(es[0], 4), max=round(es[1], 4), fft_work_measured=ws),
               stream_wvol=dict(factor=round(fw, 4), min=round(ew[0], 4), max=round(ew[1], 4), fft_work_measured=ww))
    import sfsc_refine
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(sfsc_refine.__file__))))
    commit = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    gpu = cp.cuda.runtime.getDeviceProperties(0)["name"]
    gpu = gpu.decode() if isinstance(gpu, bytes) else gpu
    out = dict({k: float(np.ceil(float(v) * 1000) / 1000) for k, v in fit.items()}, COEF_measured=round(float(coef), 3), max_relative_error=err,
               streamed_fit=rel,
               measured_on=f"{gpu}, CuPy {cp.__version__}, commit {commit}, {time.strftime('%Y-%m-%d')}",
               seconds=round(time.time() - t0), steps_per_measurement=STEPS, measurements=rows)
    path = os.path.join(root, "src", "sfsc_refine", "memory_calibration.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "measurements"}, indent=1))
    print(f"written {path}")


if __name__ == "__main__":
    main()
