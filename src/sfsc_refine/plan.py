"""The planner: how a run uses this machine, decided from the machine and the problem; the numbers a run computes do not
depend on it (every choice here leaves them unchanged: GPU-resident or streamed objective, the two halves together or taking
turns, the gradient batch, the evaluation batch as a multiple of 5, the coefficient cache).

    plan(machine, problem)  ->  ExecutionPlan     a pure function; `machine.detect()` gives the machine

Problem: particles per half (the larger half), box D, the weight-volume box s (RELION 5 pseudo-subtomograms) or None, and
whether both halves must run at the same time (Dynamic K between halves: each half waits for the other at every check).

Preference, first that fits in the GPU budget (`Machine.gpu_budget_gb` less a margin, 10 %, 20 % on WSL2, where an overrun is
not an error but a silent move to host memory):
  1. objective.gpu (all particles' spline coefficients resident), both halves on the GPU at once;
  2. objective.gpu, the halves taking turns (a waiting half frees its arrays; its CUDA context stays);
  3. objective.stream, the largest evaluation batch (40 down to 5), gradient batch (8 down to 1) and coefficient cache that
     fit; when both halves must be alive they take turns (two streamed halves at once would share the GPU's compute and halve
     the room for the cache).
Without a GPU there is no plan (the objectives need one).

Memory per half (`footprint`), bytes per voxel of the box (V = D^3) plus one CUDA context per process (CONTEXT_GB):
  gpu     GPU_PARTICLE x n + GPU_GBATCH x gbatch + GPU_FIXED
  stream  COEF x cached + max(STREAM_FLOOR, STREAM_EVAL_FIXED + STREAM_EVAL_SBATCH x sbatch, STREAM_GRAD_FIXED +
          STREAM_GRAD_GBATCH x gbatch) + FFT_WORK: the largest of the steps of a pass, which do not hold their arrays at the
          same time (the evaluation step: its batch of rotated particles and weights; the gradient step: its working arrays;
          the floor: the rest, when both batches are small), plus cuFFT's work area (measured 10 Dec 2026: a sum of the two
          batch terms was off by -15..+8 %)
          with weight volumes the same form with STREAM_WVOL_FLOOR, ..._EVAL_FIXED, ..._EVAL_SBATCH, ..._GRAD_FIXED,
          ..._GRAD_GBATCH (fitted on their own: the weight-volume gradient holds other arrays than the plain one)
          FFT_WORK = 128 (counted, b: one complex128 array on the 2x grid, 16 x 8; cuFFT needs it for the 2x-grid transforms of
          some boxes: measured 128 at box 41, 0 at box 25; counted for every box, an upper bound)
Counted values (b, from the arrays in objective.gpu and objective.stream; COUNTED): COEF = 64 (float64 spline coefficients on
the 2x grid), a particle set = 12 (a rotated particle in float64, its wedge weights in float32); GPU_PARTICLE = 64 + 3 x 12
(coefficients, the current and trial sets and one more: an upper count), GPU_GBATCH = 300 (the gradient's working arrays per
batched particle, an upper count of the temporaries), GPU_FIXED = 600; streamed: EVAL_SBATCH = 12, GRAD_GBATCH = 312, both
FIXED = 64 + 600 (one particle's coefficients and the per-voxel tables); with weight volumes EVAL_SBATCH = 32 (the rotated
particle and its weight volume, both float64, and their temporaries; 28.7 measured on one GPU), GRAD_GBATCH = 312 (the plain
gradient's count, an upper count for this one), both FIXED = 672 (+ one weight volume's spline coefficients). A calibration
file measured on a GPU (`tests/gpu/calibrate_memory.py`: least squares, the streamed fits lifted to an upper bound of the
measured peaks) replaces them: CALIBRATION.
Host memory (advisory): the particles, float64 (float32 with the External job's host_float32), and the weight volumes.
`record(folder, problem)` writes the machine and the plan into a run folder (plan.json); in this version the pipelines call it
at the start of each half and the External job once, and nothing they do depends on it.
"""
import json
import os
from dataclasses import asdict, dataclass, field
from sfsc_refine.utils.errors import program

GIB = 2 ** 30
CALIBRATION = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory_calibration.json")
COUNTED = dict(COEF=64.0, GPU_PARTICLE=100.0, GPU_GBATCH=300.0, GPU_FIXED=600.0, STREAM_SBATCH=12.0, STREAM_GBATCH=312.0,
               STREAM_FLOOR=0.0, STREAM_EVAL_FIXED=664.0, STREAM_EVAL_SBATCH=12.0, STREAM_GRAD_FIXED=664.0,
               STREAM_GRAD_GBATCH=312.0, STREAM_WVOL_FLOOR=0.0, STREAM_WVOL_EVAL_FIXED=672.0, STREAM_WVOL_EVAL_SBATCH=32.0,
               STREAM_WVOL_GRAD_FIXED=672.0, STREAM_WVOL_GRAD_GBATCH=312.0, FFT_WORK=128.0, CONTEXT_GB=0.5,
               source="counted (not calibrated)")
FITTED = ("GPU_PARTICLE", "GPU_GBATCH", "GPU_FIXED", "STREAM_FLOOR", "STREAM_EVAL_FIXED", "STREAM_EVAL_SBATCH",
          "STREAM_GRAD_FIXED", "STREAM_GRAD_GBATCH", "STREAM_WVOL_FLOOR", "STREAM_WVOL_EVAL_FIXED", "STREAM_WVOL_EVAL_SBATCH",
          "STREAM_WVOL_GRAD_FIXED", "STREAM_WVOL_GRAD_GBATCH", "CONTEXT_GB")
EVAL_BATCHES = (40, 35, 30, 25, 20, 15, 10, 5)          # multiples of the sums' batch, 5 (the summation order is fixed by it)
GRAD_BATCHES = (8, 4, 2, 1)


def model():
    """The memory model: the calibration file if there is one, else the counted values."""
    if os.path.exists(CALIBRATION):
        m = json.load(open(CALIBRATION))
        return dict(COUNTED, **{k: float(m[k]) for k in FITTED if k in m},
                    source=f"calibrated ({os.path.basename(CALIBRATION)}: {m.get('measured_on', '?')})")
    return dict(COUNTED)


@dataclass(frozen=True)
class Problem:
    n: int                          # particles per half (the larger half)
    D: int                          # box (ours, odd)
    wvol_box: int = None            # RELION's even box s of the weight volumes, or None
    together: bool = True           # both halves must run at the same time (Dynamic K between halves)
    host_float32: bool = False      # particles kept in float32 on the host (the External job)


@dataclass(frozen=True)
class ExecutionPlan:
    code: str                       # "gpu" | "stream" | None (no plan)
    halves: str                     # "together" | "turns" | "one after the other"
    gpu: int = 0
    gpu_budget_gb: float = 0.0
    margin: float = 0.0
    need_gb_per_half: float = 0.0
    gbatch: int = 8
    sbatch: int = 40
    cache_gb: float = 0.0
    ram_need_gb: float = 0.0
    ram_budget_gb: float = 0.0
    threads_per_half: int = 1
    model: str = ""
    reason: list = field(default_factory=list)

    def as_dict(self):
        return asdict(self)

    def text(self):
        if self.code is None:
            return "No plan: " + " ".join(self.reason)
        L = [f"objective {self.code}, halves {self.halves}; GPU {self.gpu}: budget {self.gpu_budget_gb:.1f} GiB, margin "
             f"{100 * self.margin:.0f} %, about {self.need_gb_per_half:.1f} GiB per half",
             f"gradient batch {self.gbatch}" + (f", evaluation batch {self.sbatch}, coefficient cache {self.cache_gb:.1f} GiB"
                                                 if self.code == "stream" else ""),
             f"host memory about {self.ram_need_gb:.1f} GiB of {self.ram_budget_gb:.1f}; {self.threads_per_half} CPU threads per half",
             f"memory model: {self.model}"]
        return "\n".join(L + ["why: " + r for r in self.reason])


def footprint(code, n, D, gbatch=8, sbatch=40, cache_particles=0, wvol_box=None, m=None):
    """Bytes of GPU memory per half (module docstring), without the CUDA context. wvol_box: RELION's box s of the weight
    volumes, or None; their GPU arrays are on this box D (s + 1), so s itself enters only the host memory (`host_need`)."""
    m = model() if m is None else m
    V = float(D) ** 3
    if code == "gpu":
        b = n * m["GPU_PARTICLE"] + min(gbatch, n) * m["GPU_GBATCH"] + m["GPU_FIXED"]
    elif code == "stream":
        k = "STREAM_" if wvol_box is None else "STREAM_WVOL_"
        b = cache_particles * m["COEF"] + m["FFT_WORK"] + max(m[k + "FLOOR"], m[k + "EVAL_FIXED"] + min(sbatch, n) * m[k + "EVAL_SBATCH"],
                                                              m[k + "GRAD_FIXED"] + min(gbatch, n) * m[k + "GRAD_GBATCH"])
    else:
        raise ValueError(code)
    return b * V


def host_need(problem, halves_at_once):
    """GiB of host memory (advisory): each half's particles (float64, or float32) and weight volumes (float32)."""
    per = problem.n * float(problem.D) ** 3 * (4 if problem.host_float32 else 8)
    if problem.wvol_box is not None:
        per += problem.n * float(problem.wvol_box) ** 3 * 4
    return halves_at_once * per / GIB


def plan(machine, problem, m=None):
    m = model() if m is None else m
    if not machine.gpus:
        return ExecutionPlan(None, "", reason=["no GPU visible: the objectives need one (the CPU path was removed)"], model=m["source"])
    reason = []
    if len(machine.gpus) > 1:
        reason.append(f"{len(machine.gpus)} GPUs visible; this version runs both halves on GPU 0")
    budget = machine.gpu_budget_gb(0)
    margin = 0.20 if machine.wsl else 0.10
    procs = 2 if problem.together else 1
    usable = budget * (1 - margin) - procs * m["CONTEXT_GB"]          # GiB for the arrays of the halves
    at_once = "together" if problem.together else "one after the other"
    res = footprint("gpu", problem.n, problem.D, 8, m=m) / GIB          # objective.gpu has no weight-volume mode
    choice = None
    if problem.wvol_box is None and (procs * res <= usable):
        choice = dict(code="gpu", halves=at_once, need=res, gbatch=8, sbatch=40, cache=0.0)
        reason.append(f"all coefficients resident: {res:.1f} GiB per half; {procs} at once fit in {usable:.1f} GiB")
    elif problem.wvol_box is None and problem.together and res <= usable:
        choice = dict(code="gpu", halves="turns", need=res, gbatch=8, sbatch=40, cache=0.0)
        reason.append(f"all coefficients resident: {res:.1f} GiB per half; two at once ({2 * res:.1f}) do not fit in {usable:.1f} "
                      f"GiB, one does: the halves take turns")
    else:
        if problem.wvol_box is not None:
            reason.append("weight volumes (RELION 5 pseudo-subtomograms): the streamed objective")
        else:
            reason.append(f"all coefficients resident need {res:.1f} GiB per half, more than {usable:.1f} GiB: streamed")
        halves = "turns" if problem.together else at_once
        per = m["COEF"] * float(problem.D) ** 3 / GIB                    # one particle's coefficients, GiB
        for sb in EVAL_BATCHES:
            for gb in GRAD_BATCHES:
                need = footprint("stream", problem.n, problem.D, gb, sb, 0, problem.wvol_box, m) / GIB
                if need <= usable:
                    cache_n = int(min(problem.n, (usable - need) // per))
                    choice = dict(code="stream", halves=halves, need=need + cache_n * per, gbatch=gb, sbatch=sb, cache=cache_n * per)
                    reason.append(f"streamed, halves {halves}: evaluation batch {sb}, gradient batch {gb}, coefficient cache "
                                  f"{cache_n * per:.1f} GiB ({cache_n} of {problem.n} particles)")
                    break
            if choice:
                break
        if choice is None:
            return ExecutionPlan(None, "", gpu_budget_gb=budget, margin=margin, model=m["source"],
                                 reason=reason + [f"even the streamed objective with batches 5 and 1 needs more than {usable:.1f} "
                                                  "GiB of GPU memory"])
    at = 2 if choice["halves"] in ("together", "turns") and problem.together else 1
    ram_need, ram_budget = host_need(problem, at), machine.ram_budget_gb()
    if ram_need > ram_budget:
        reason.append(f"host memory: about {ram_need:.1f} GiB needed, {ram_budget:.1f} available (advisory)")
    return ExecutionPlan(choice["code"], choice["halves"], 0, round(budget, 2), margin, round(choice["need"], 2), choice["gbatch"],
                         choice["sbatch"], round(choice["cache"], 2), round(ram_need, 2), round(ram_budget, 2),
                         max(1, machine.cores // at), m["source"], reason)


def record(folder, problem, log=print):
    """Advisory in this version: the machine and the plan for `problem`, written to <folder>/plan.json and logged; the run keeps
    its own settings. A failure of the planner is logged and never stops the run."""
    try:
        from sfsc_refine import machine as mc
        mach = mc.detect()
        p = plan(mach, problem)
        with open(os.path.join(str(folder), "plan.json"), "w") as f:
            json.dump(dict(advisory=True, machine=mc.as_dict(mach), problem=asdict(problem), plan=p.as_dict()), f, indent=1)
        log("[plan] advisory (the run uses its own settings): " + p.text().replace("\n", "; "))
        return p
    except Exception as e:                       # noqa: BLE001 (advisory: never stops a run)
        log(f"[plan] the planner failed (advisory; the run goes on): {type(e).__name__}: {e}")
        return None


def _options():
    from sfsc_refine.utils.cli import Options
    return Options(values=("n", "box", "wvol-box"), flags=("one-half", "host-float32", "json"), prog="sfsc-plan")


OPTIONS = _options()


@program
def main():
    """sfsc-plan --n=N --box=D [--wvol-box=S] [--one-half] [--host-float32] [--json]: the plan for this machine."""
    import sys
    from sfsc_refine import machine as mc
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__ + "\n" + main.__doc__)
    a = OPTIONS.parse(sys.argv[1:])
    a.update({f: "1" for f in ("one-half", "host-float32", "json") if f"--{f}" in sys.argv[1:]})
    if "n" not in a or "box" not in a:
        raise SystemExit("--n=N (particles per half) and --box=D are needed")
    pr = Problem(int(a["n"]), int(a["box"]), int(a["wvol-box"]) if "wvol-box" in a else None, together="one-half" not in a,
                 host_float32="host-float32" in a)
    mach = mc.detect()
    p = plan(mach, pr)
    if "json" in a:
        print(json.dumps(dict(machine=mc.as_dict(mach), problem=asdict(pr), plan=p.as_dict()), indent=1))
    else:
        g = mach.gpus[0] if mach.gpus else None
        print(f"machine: {len(mach.gpus)} GPU(s)" + (f", GPU 0 {g.name} ({g.total_gb:.1f} GiB, {g.free_gb:.1f} free)" if g else "")
              + (", WSL2" if mach.wsl else "") + f"; {mach.cores} cores; {mach.ram_available_gb:.1f} GiB host memory available")
        print(f"problem: {pr.n} particles per half, box {pr.D}" + (f", weight volumes {pr.wvol_box}" if pr.wvol_box else "")
              + ("" if pr.together else ", one half"))
        print(p.text())


if __name__ == "__main__":
    main()
