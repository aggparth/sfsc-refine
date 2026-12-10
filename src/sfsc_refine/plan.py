"""The planner: how a run uses this machine, decided from the machine and the problem. The gradient batch, the evaluation batch
(a multiple of 5), the coefficient cache and whether the two halves take turns leave every number unchanged; the GPU-resident
and the streamed objective agree to rounding (J within 1.5e-16, gradients within 5e-16, measured 28 Nov 2026), so one comparison
should use one objective (each run records the one it used).

    plan(machine, problem)  ->  ExecutionPlan     a pure function; `machine.detect()` gives the machine
    choose(...)             ->  RunChoice         what a half runs with: forced by --code=gpu|stream, or the plan (--code=auto,
                                                  the default since 11 Dec 2026), shared by the two halves of a pair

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

RunChoice (`choose`), used by pipelines.real_data, pipelines.simulated (one call per half) and relion.external_job (one call for
both halves):
  forced     --code=gpu or --code=stream: that objective with today's batches (gradient 8, evaluation 40, cache from the setting
             stream_cache_gb); turns only when asked (--gpu-turns), exactly the behaviour before 11 Dec 2026.
  auto       a half resuming a checkpoint keeps the checkpoint's objective (its fingerprint names it; another objective would start
             the half again). Otherwise the pair's plan: the first half of a pair to get here plans and writes pair_plan.json in
             the pair's sync folder (created exclusively); the other half reads it, so both use the same objective and the same
             turns even if the first half already holds GPU memory when the second one looks. A resumed pair reuses its file.
             --gpu-turns still forces turns.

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
measured peaks) replaces them, one file per GPU model in memory_calibration/ (`calibration_file`; until 11 Dec 2026 one
file, measured on the RTX 4070 SUPER only, which underestimated the streamed objective on an RTX 3090 by 18-20 %). For a GPU
model without a file the planner takes the largest value of each coefficient over the calibrated models (every term of the
footprint grows with each coefficient, so this is the most cautious of them; it is not a measurement of that GPU) and says so.
Host memory (advisory): the particles, float64 (float32 with the External job's host_float32), and the weight volumes.
`record(folder, problem, choice)` writes the machine, the plan and what the run uses into a run folder (plan.json) and logs it.
"""
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from sfsc_refine.utils.errors import UserError, program

GIB = 2 ** 30
CALIBRATION_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory_calibration")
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


def gpu_slug(name):
    """A GPU model's name as a file name: 'NVIDIA GeForce RTX 3090' -> 'nvidia-geforce-rtx-3090'."""
    return re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-")


def calibration_file(gpu_name):
    return os.path.join(CALIBRATION_DIR, gpu_slug(gpu_name) + ".json")


def calibrations():
    """{GPU model slug: calibration dict} of every file in CALIBRATION_DIR."""
    out = {}
    if os.path.isdir(CALIBRATION_DIR):
        for f in sorted(os.listdir(CALIBRATION_DIR)):
            if f.endswith(".json"):
                out[f[:-5]] = json.load(open(os.path.join(CALIBRATION_DIR, f)))
    return out


def model(gpu_name=None):
    """The memory model for the GPU model gpu_name: its calibration file; for a model without one, the largest value of each
    fitted coefficient over the calibrated models (the most cautious, not a measurement); with no calibration, the counted
    values."""
    cal = calibrations()
    if gpu_name is not None and gpu_slug(gpu_name) in cal:
        m = cal[gpu_slug(gpu_name)]
        return dict(COUNTED, **{k: float(m[k]) for k in FITTED if k in m},
                    source=f"calibrated on this GPU model ({m.get('measured_on', '?')})")
    if cal:
        out = dict(COUNTED, **{k: max(float(c[k]) for c in cal.values() if k in c) for k in FITTED
                               if any(k in c for c in cal.values())})
        out["source"] = (f"no calibration for {gpu_name or 'this GPU'}: the largest value of each coefficient over the "
                         f"{len(cal)} calibrated GPU model(s) ({', '.join(sorted(cal))}), not measured here")
        return out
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
    m = model(machine.gpus[0].name if machine.gpus else None) if m is None else m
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


@dataclass(frozen=True)
class RunChoice:
    """What a half runs with (module docstring, RunChoice)."""
    code: str                       # "gpu" | "stream"
    turns: bool                     # the two halves take turns on the GPU (kratchet.GpuTurn)
    gbatch: int = 8
    sbatch: int = 40
    cache_gb: float = None          # None: the setting stream_cache_gb (the behaviour before 11 Dec 2026)
    source: str = ""                # what decided it

    def settings(self):
        """The RunSettings fields this choice sets (objective.settings)."""
        return dict(gbatch=int(self.gbatch), sbatch=int(self.sbatch), cache_gb=self.cache_gb)

    def text(self):
        return (f"objective {self.code}, halves {'take turns' if self.turns else 'not taking turns'}, gradient batch {self.gbatch}"
                + (f", evaluation batch {self.sbatch}, coefficient cache "
                   + ("from the setting stream_cache_gb" if self.cache_gb is None else f"{self.cache_gb:.2f} GiB")
                   if self.code == "stream" else "") + f" ({self.source})")


CODES = ("auto", "gpu", "stream")


def _read_choice(path, wait_s=60.0):
    """The RunChoice in a pair_plan.json; the file is created exclusively and written at once, so a half that finds it empty or
    partial waits up to wait_s for the other half to finish writing it."""
    t0 = time.time()
    while True:
        try:
            d = json.load(open(path))
            return RunChoice(**{k: d["choice"][k] for k in ("code", "turns", "gbatch", "sbatch", "cache_gb")},
                             source=f"the pair's plan ({os.path.basename(str(path))}, made {d.get('made', '?')} by {d.get('by', '?')})")
        except (OSError, ValueError, KeyError):
            if time.time() - t0 > wait_s:
                raise UserError(f"{path}: the pair's plan cannot be read; remove it to plan again, or give --code=gpu|stream")
            time.sleep(1.0)


def choose(code, problem, turns=None, pair_file=None, checkpoint_code=None, machine=None, by="", log=print):
    """What a half runs with (module docstring, RunChoice). code: "auto", "gpu" or "stream" (None: "auto"); turns: True (forced,
    --gpu-turns), False (forced off) or None (forced code: off; auto: as planned); pair_file: the pair's pair_plan.json (None: no
    pair, e.g. the External job, which plans once for both halves); checkpoint_code: the objective named by this half's
    passes checkpoint (optimise.passes.code_of_checkpoint), or None; machine: for tests (None: machine.detect()); by: who plans
    (recorded in the pair's file)."""
    code = "auto" if code is None else code
    if code not in CODES:
        raise UserError(f"--code={code}: auto, gpu or stream (the CPU path was removed)")
    if code != "auto":
        return RunChoice(code, bool(turns), source=f"--code={code}" + (", --gpu-turns" if turns else ""))
    if pair_file is not None and os.path.exists(str(pair_file)):
        ch = _read_choice(pair_file)
    else:
        if machine is None:
            from sfsc_refine import machine as mc
            machine = mc.detect()
        p = plan(machine, problem)
        if p.code is None:
            raise UserError("the planner found no way to run on this machine: " + p.text()
                            + "\n(give --code=gpu|stream to run anyway; the setting gpu_memory_gb sets the GPU memory to use)")
        ch = RunChoice(p.code, p.halves == "turns", p.gbatch, p.sbatch, p.cache_gb if p.code == "stream" else None,
                       source="planned: " + "; ".join(p.reason))
        if pair_file is not None:                      # the first half of the pair: its plan is the pair's
            os.makedirs(os.path.dirname(str(pair_file)), exist_ok=True)
            try:
                fd = os.open(str(pair_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:                    # the other half was first after all: use its plan
                ch = _read_choice(pair_file)
            else:
                with os.fdopen(fd, "w") as f:
                    json.dump(dict(choice=asdict(ch), plan=p.as_dict(), problem=asdict(problem), by=by,
                                   made=time.strftime("%Y-%m-%d %H:%M:%S")), f, indent=1)
    if checkpoint_code is not None and checkpoint_code != ch.code:   # resume with the objective the checkpoint was made with
        log(f"[plan] this half's checkpoint was made with objective {checkpoint_code}; kept so that it resumes (the plan says "
            f"{ch.code}); batches as before 11 Dec 2026")
        ch = RunChoice(checkpoint_code, ch.turns, source=f"the checkpoint's objective ({ch.source})")
    if turns and not ch.turns:
        ch = RunChoice(ch.code, True, ch.gbatch, ch.sbatch, ch.cache_gb, ch.source + "; --gpu-turns")
    elif turns is False and ch.turns:
        ch = RunChoice(ch.code, False, ch.gbatch, ch.sbatch, ch.cache_gb, ch.source + "; turns off (forced)")
    return ch


def record(folder, problem, choice=None, log=print):
    """The machine, the plan for `problem` and what the run uses (`choice`, a RunChoice), written to <folder>/plan.json and
    logged. A failure of the planner here is logged and never stops the run (the choice was made before)."""
    try:
        from sfsc_refine import machine as mc
        mach = mc.detect()
        p = plan(mach, problem)
        with open(os.path.join(str(folder), "plan.json"), "w") as f:
            json.dump(dict(machine=mc.as_dict(mach), problem=asdict(problem), plan=p.as_dict(),
                           used=None if choice is None else asdict(choice)), f, indent=1)
        if choice is not None:
            log("[plan] used: " + choice.text())
        log("[plan] the planner on this machine now: " + p.text().replace("\n", "; "))
        return p
    except Exception as e:                       # noqa: BLE001 (a record: never stops a run)
        log(f"[plan] the planner failed (the run goes on with its choice): {type(e).__name__}: {e}")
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
