#!/usr/bin/env python3
"""Makes tests/data/gpu_reference.npz, the stored values that tests/gpu/test_gpu_objective.py compares the current GPU code with:

  cpu_rotation_*   J, rotation gradient and shift gradient of the removed CPU-rotation objective (objective.fast: the particles
                   rotated on the CPU by scipy, the sums on the GPU) on CPU_ROTATION_CASE, so that objective.gpu is still checked
                   against an independent rotation after the CPU path was removed (10 Dec 2026);
  gpu_*            the same three numbers from objective.gpu at the same commit;
  traj_<name>_*    each reference trajectory of gpu_inputs.TRAJECTORIES (optimise.passes, fixed K), run twice; noise_<name>_*
                   holds the differences between the two runs (the GPU's addition order may vary, so two runs of the same code
                   need not be bit-identical);
  meta             the commit of the package that made the values, the GPU, and the CuPy and NumPy versions (json text).

Run once on a machine with a CUDA GPU and the GPU free, with the package at commit ea1eec1 (the last with objective.fast) first
on the path and this script from the current tree:
    git worktree add <dir> ea1eec1          (or any clone checked out at ea1eec1)
    PYTHONPATH=<dir>/src python tests/gpu/make_reference_values.py tests/data/gpu_reference.npz
(The module settings set below are those of that commit; since 11 Dec 2026 the package carries them in RunSettings, and
gpu_inputs.trajectory uses whichever the package on the path has.)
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


def main(out):
    import cupy as cp
    import sfsc_refine
    from sfsc_refine.objective import fast as sf
    from sfsc_refine.objective import gpu as sg
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(sfsc_refine.__file__))))
    commit = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", root, "status", "--porcelain", "--", "src"], capture_output=True, text=True).stdout.strip()
    assert commit and not dirty, f"the package's src must be a clean checkout (commit {commit!r})"
    vals = {}

    c = gi.CPU_ROTATION_CASE
    P, _, R, tau = gi.synthetic(c["D"], c["n"], c["seed"])
    for m in (sf, sg):
        m.SHELLS = (1, c["K"] + 1)
        m.SHELL_W = None
    for key, obj in (("cpu_rotation", sf.Objective(P, gi.ones_mask(c["D"]), njobs=4, grad_fields="rotated")),
                     ("gpu", sg.Objective(P, gi.ones_mask(c["D"]), grad_fields="rotated"))):
        J, st = obj.evaluate(R, tau=tau)
        g, t = obj.gradient(R, st, tau)
        vals.update({f"{key}_J": np.float64(J), f"{key}_grad_rot": np.asarray(g), f"{key}_grad_shift": np.asarray(t)})
        del obj
        cp.get_default_memory_pool().free_all_blocks()
    vals.update(case_R=R, case_tau=tau, case_P_sum=np.float64(P.sum()), case_P_sumsq=np.float64((P ** 2).sum()))
    print(f"[cpu rotation vs gpu at {commit[:7]}] J {vals['cpu_rotation_J']:.12f} / {vals['gpu_J']:.12f}; relative differences: "
          f"rotation gradient {gi.rel(vals['gpu_grad_rot'], vals['cpu_rotation_grad_rot']):.2e}, "
          f"shift gradient {gi.rel(vals['gpu_grad_shift'], vals['cpu_rotation_grad_shift']):.2e}", flush=True)

    for name in gi.TRAJECTORIES:
        runs = []
        for r in range(2):
            t0 = time.time()
            with tempfile.TemporaryDirectory(prefix=f"traj_{name}_") as d:
                runs.append(gi.trajectory(name, d))
            cp.get_default_memory_pool().free_all_blocks()
            print(f"[trajectory {name}, run {r + 1}] accepted {runs[-1]['accepted'].tolist()}, J {runs[-1]['J_end'].tolist()} "
                  f"[{time.time() - t0:.0f} s]", flush=True)
        a, b = runs
        assert np.array_equal(a["accepted"], b["accepted"]), (name, a["accepted"], b["accepted"])
        vals.update({f"traj_{name}_{k}": v for k, v in a.items()})
        noise = dict(pose_deg=gi.pose_diff_deg(a["R"], b["R"]), shift_vox=float(np.abs(a["tau"] - b["tau"]).max()),
                     J_rel=gi.rel(b["J_steps"], a["J_steps"]))
        vals.update({f"noise_{name}_{k}": np.float64(v) for k, v in noise.items()})
        print(f"[trajectory {name}] two runs differ by {noise}", flush=True)

    meta = dict(commit=commit, gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), cupy=cp.__version__,
                numpy=np.__version__, made=time.strftime("%Y-%m-%d"), cases=dict(cpu_rotation=gi.CPU_ROTATION_CASE,
                trajectory=gi.TRAJECTORY_CASE, trajectories=gi.TRAJECTORIES))
    vals["meta"] = np.asarray(json.dumps(meta))
    np.savez(out, **vals)
    print(f"written {out}: {json.dumps(meta)}")


if __name__ == "__main__":
    main(sys.argv[1])
