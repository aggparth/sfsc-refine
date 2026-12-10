#!/usr/bin/env python3
"""Ours as a RELION 5 External job: the local-alignment step on 3D pseudo-subtomograms.

RELION's External job calls the executable with these flags (src/pipeline_jobs.cpp, External job); here the executable is
`python -m sfsc_refine.relion.external_job`:
    --o External/jobNNN/ --in_parts Extract/jobMMM/particles.star --in_3dref Reconstruct/jobKKK/half1.mrc
    [--in_mask MaskCreate/jobLLL/mask.mrc] [--j THREADS] [--<label> <value> ...]
What it does:
  1. reads the particles (`io.relion5`): 3D, CTF-premultiplied pseudo-subtomograms and their CTF^2 weight volumes; poses from
     (rlnAngle*, rlnOrigin*Angst) in the subtomogram frame; halves from rlnRandomSubset (RELION's own split: gold standard kept);
  2. K, the number of Fourier shells used. By default:
       starting K between halves: RELION's corrected FSC (Fourier shell correlation) of half 1 against half 2 at the input poses
       (`k_selection.kratchet.gold_k0`: relion_reconstruct --3d_rot --ctf of each half from RELION's own data / weight volumes,
       half 2's map registered onto half 1's, relion_postprocess with a soft sphere), RELION's last shell before the first fall
       below 0.143, as our shell on our odd box;
       Dynamic K between halves: every 5 accepted steps the same FSC at the current poses of both halves, K <- max(K, K_new), and
       once more whenever the optimiser stops (a rise cancels the stop) (`k_selection.kratchet.KRatchet`).
     The two halves run as two processes (each waits for the other at every check) that take turns on the GPU (the planner's
     choice for two streamed halves; --gpu_turns 0 | 1 forces it).
     Other options: --dynamic_k_every 0 (K0 kept for the whole run; the halves then run one after the other), --k N (a fixed
     K). The log calls the halves "half A (RELION half 1)" and "half B (RELION half 2)".
  3. each half on the GPU with the streamed objective in weight-volume mode (`objective.stream`, RunSettings.weight_volumes):
     `optimise.passes.passes` (code "stream"), with FAST_VARIANT below and translations on;
  4. writes <o>/particles.star (the input star with the six pose columns replaced), <o>/optimisation_set.star (when the input has
     one next to it or --opt_set is given), RELION_OUTPUT_NODES.star, and RELION_JOB_EXIT_SUCCESS (or _FAILURE with the error in
     <o>/run.err); <o>/ours_external.json records the settings, K (and Dynamic K's history), steps and the code version.
Batches and the coefficient cache: chosen by the planner for this GPU (sfsc_refine.plan; since 11 Dec 2026; logged as "[plan]" in
run.out and kept in <o>/plan.json and <o>/run_plan.json, which the halves read); --sbatch (evaluation batch, a multiple of 5)
or --gbatch (gradient batch) forces the batches used before (40 and 8 unless given) with the cache from the setting
stream_cache_gb. None of these changes a number. On a shared GPU the planner uses the free memory it finds at the start, much
of it for the cache; the setting gpu_memory_gb caps what it may use.
Optional labels: --cap (accepted-step ceiling per pass, 3000) --max_passes (3) --sbatch --gbatch --weps (1e-3) --opt_set (path)
--starting_k (between_halves; the only choice) --dynamic_k_every (accepted steps between K checks, 5; 0 = K0 fixed) --gpu_turns
(1 | 0; as planned, 1 for two streamed halves) --ram_margin (GB left free, 26) --k (fixed K instead) --halves (1,2 or one of them, for tests; only without Dynamic K).
Old labels still work, with a note in run.out: --k0 ab (now --starting_k between_halves), --k_update (--dynamic_k_every).
"""
import json
import os
import signal
import subprocess
import sys
import time
import traceback

import numpy as np

from sfsc_refine.k_selection import kratchet as krm
from sfsc_refine.utils.errors import UserError, program

# the values of pipelines.real_data.FAST_VARIANT, repeated here instead of imported
FAST_VARIANT = dict(grad_fields="rotated", step_rule="grow", stop_rel=1e-6)
HALF_NAME = {1: "A", 2: "B"}                     # kratchet's names of the two halves (gold rule: A = rlnRandomSubset 1)


def half_label(h):
    """The half's name in the log: "half A (RELION half 1)" ("half 1" in logs written until 10 Dec 2026)."""
    return f"half {HALF_NAME[h]} (RELION half {h})"


def args_of(argv):
    a, i = {}, 0
    while i < len(argv):
        if argv[i].startswith("--"):
            k = argv[i][2:]
            if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                a[k] = argv[i + 1]; i += 2
            else:
                a[k] = "1"; i += 1
        else:
            i += 1
    return a


# the labels this job reads (RELION gives o, in_parts, in_3dref, in_mask, j; the rest are the job's own labels)
LABELS = {"o", "in_parts", "in_3dref", "in_mask", "j", "cap", "max_passes", "sbatch", "gbatch", "weps", "opt_set", "starting_k",
          "dynamic_k_every", "gpu_turns", "ram_margin", "k", "halves", "k_stop", "_child"}
RENAMED = {"k0": ("starting_k", {"ab": "between_halves"}), "k_update": ("dynamic_k_every", None)}   # old label -> new (10 Dec 2026)


def rename_labels(a, log=None):
    """The labels with the old names in RENAMED replaced by the new ones (a note in the log for each)."""
    out = {}
    for k, v in a.items():
        if k in RENAMED:
            new, values = RENAMED[k]
            nv = (values or {}).get(v, v)
            if new in a and a[new] != nv:
                raise UserError(f"--{k} {v} and --{new} {a[new]} both given")
            if log is not None:
                log(f"[in] label --{k} {v} is now --{new} {nv} (the old label still works)")
            k, v = new, nv
        out[k] = v
    return out


def check_labels(a, log):
    """A label close to one of LABELS (a misspelling: --gpu_turn, --k_updat) stops the job; another unknown label (RELION may add
    its own) is reported in run.out and not used. Removed labels stop the job with the reason."""
    import difflib
    if "k_saturate" in a:
        raise UserError("--k_saturate was removed (the count stop); Dynamic K stops when converged")
    for k in sorted(set(a) - LABELS - set(RENAMED)):
        near = difflib.get_close_matches(k, sorted(LABELS - {"_child"}), n=1, cutoff=0.75)
        if near:
            raise UserError(f"unknown label --{k} (did you mean --{near[0]}?); labels: "
                            f"{' '.join('--' + x for x in sorted(LABELS - {'_child'}))}")
        log(f"[in] label --{k} is not used by this job (ignored)")


def settings(a):
    """The K settings from the labels (defaults: starting K between halves, Dynamic K between halves)."""
    a = rename_labels(a)
    if a.get("starting_k", "between_halves") != "between_halves":
        raise UserError(f"--starting_k {a['starting_k']}: only between_halves")
    k = dict(k0="ab", every=int(a.get("dynamic_k_every", 5)), rule="gold", stop="converged",   # k0, rule, stop: recorded as
             gpu_turns=None if "gpu_turns" not in a else a["gpu_turns"] == "1")            # before; turns: None = as planned
    if not (a.get("k_stop", "converged") == "converged" and "k_saturate" not in a):
        raise UserError("--k_stop count and --k_saturate were removed: Dynamic K stops only where the poses have converged")
    k["dynamic"] = "k" not in a and k["every"] > 0
    return k


def make_relion_work(ps, out):
    """<o>/relion_work: what kratchet reads (`relion.score.read_particles_star`): particles.star with optics group 1 of the
        input (box and
    pixel size are the same in every group: Rel5Particles.optic asserts it) and one row per particle (position i in the input star):
    parts/p<i>.mrc and parts/w<i>.mrc, links to RELION's own <i>_data.mrc and <i>_weights.mrc. Nothing is copied."""
    from sfsc_refine.io import relion5 as rio
    rw = os.path.abspath(os.path.join(out, "relion_work"))   # absolute: kratchet runs RELION inside its own work folders
    os.makedirs(os.path.join(rw, "parts"), exist_ok=True)
    ps.pixel_size(), ps.box()                                   # the same in every optics group (asserts)
    rows = []
    for i in range(ps.n):
        for src, nm in zip(ps.files(i), (f"p{i}.mrc", f"w{i}.mrc")):
            dst, src = os.path.join(rw, "parts", nm), os.path.abspath(src)
            if not os.path.exists(src):
                raise UserError(f"particle file missing: {src}")
            if os.path.islink(dst) and os.readlink(dst) == src:
                continue
            if os.path.lexists(dst):
                raise UserError(f"{dst} exists and is not a link to {src}")
            try:
                os.symlink(src, dst)
            except OSError as e:
                raise RuntimeError(f"relion_work needs symbolic links ({e}); run the External job on a disk that has them") from None
        rows.append([f"parts/p{i}.mrc", f"parts/w{i}.mrc", "0", "0", "0", "0", "0", "0", "1"])
    oc_ = ps.optics["cols"]
    miss = [c for c in ("rlnVoltage", "rlnSphericalAberration", "rlnAmplitudeContrast") if c not in oc_]
    if miss:
        raise UserError(f"optics without {miss}: relion_reconstruct (ObservationModel::loadSafely) then reads no particles")
    orow = list(ps.optics["rows"][0])
    orow[oc_.index("rlnOpticsGroup")] = "1"
    rio.write_star(os.path.join(rw, "particles.star"),
                   [dict(name="optics", kind="table", cols=list(oc_), rows=[orow]),
                    dict(name="particles", kind="table", cols=list(krm.COLS), rows=rows)])
    return rw


def ram_need_gb(n, D, s, max_passes=1):
    """Host memory (GB) of one half's arrays with RunSettings.host_float32: particles float32 on our box D^3, weight volumes
    s^3 float32, and from pass 2 on one float32 re-centred copy of the particles; x 1.22 for the rest. Without host_float32 the
    particles also have a float64 copy in passes(), about 50 MB per particle at D = 145 (float32 particles + float64 copy + weight
    volumes). run_one_half records each half's peak (peak_rss_gb). The factor 1.22 is the measured ratio of peak memory to the
    arrays for one pass on bin-2 data: 1.218 (half 1, 1667 particles, 45.64 GB) and 1.215 (half 2, 1764 particles, 48.17 GB)."""
    return n * ((2 if int(max_passes) > 1 else 1) * D ** 3 + s ** 3) * 4 / 2 ** 30 * 1.22


def mem_available_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 2 ** 20
    return float("nan")


def load_half(ps, sel, D, s):
    from sfsc_refine.io import relion5 as rio
    P = np.empty((len(sel), D, D, D), dtype=np.float32)
    W = []
    for j, i in enumerate(sel):
        d, w, _ = rio.load_pseudo_subtomo(*ps.files(i))
        P[j] = d
        W.append(w)
    return P, W


def run_choice(a, ks, problem, machine=None, log=print):
    """The batches, cache and GPU turns of both halves (plan.RunChoice; the objective is always the streamed one, for the weight
    volumes): --sbatch or --gbatch forces the batches used before 11 Dec 2026 (40 and 8 unless given; cache from the setting
    stream_cache_gb); otherwise the planner's (plan.choose). --gpu_turns forces the turns either way."""
    from sfsc_refine import plan as pl
    if "sbatch" in a or "gbatch" in a:
        return pl.RunChoice("stream", ks["gpu_turns"] is not False, int(a.get("gbatch", 8)), int(a.get("sbatch", 40)), None,
                            source="--sbatch / --gbatch" + ("" if ks["gpu_turns"] is None else ", --gpu_turns"))
    try:
        ch = pl.choose("auto", problem, turns=ks["gpu_turns"], machine=machine, log=log)
    except UserError as e:                                      # the job's own way to force the batches
        raise UserError(str(e).split("\n(give --code")[0] + "\n(give --sbatch and --gbatch to run anyway; the setting "
                        "gpu_memory_gb sets the GPU memory to use)") from None
    if ch.code != "stream":                                     # weight volumes: the planner never picks the resident objective
        raise RuntimeError(f"the planner chose objective {ch.code} for weight volumes")
    return ch


def load_choice(out):
    """The parent's RunChoice for the halves (<o>/run_plan.json)."""
    from sfsc_refine import plan as pl
    d = json.load(open(os.path.join(out, "run_plan.json")))
    return pl.RunChoice(**d)


def stream_settings(a, s, W, choice):
    """One half's run settings (objective.settings.RunSettings): the batches and cache of `choice` (plan.RunChoice; memory only:
    the summation order is fixed by the sums' batch of 5 and each particle's gradient is computed on its own, so the values do
    not change); the weight volumes W on RELION's even box s (scale s / (s + 1)) and their threshold; the particles float32 on
    the host (no float64 copy). Until 11 Dec 2026 these were set on objective.stream and optimise.passes, and K on
    objective.stream by StreamRatchet; KRatchet now sets the running objective's shells itself."""
    from sfsc_refine.objective.settings import RunSettings
    return RunSettings(weight_volumes=W, wscale=s / (s + 1.0), weps=float(a.get("weps", 1e-3)), host_float32=True,
                       **choice.settings())


def run_one_half(a, out, h, K0, k0rec, ks, log, choice=None, log_file=None):
    """One half (in this process): load, optional ratchet (Dynamic K between halves), `optimise.passes.passes`; returns (sel,
        R, tau, info). With Dynamic K the half writes a heartbeat in kr_sync and stops while waiting at a check when the other
        half has stopped (k_selection.pair.HalfPair; the parent also stops the other half when one fails)."""
    from sfsc_refine.io import relion5 as rio
    from sfsc_refine.optimise import passes as tf
    ps = rio.Rel5Particles(a["in_parts"], project_dir=os.getcwd())
    s, D = ps.box(), ps.box() + 1
    halves = ps.halves()
    R_all, tau_all = ps.poses()
    sel = np.where(halves == h)[0]
    t0 = time.time()
    P, W = load_half(ps, sel, D, s)
    choice = load_choice(out) if choice is None else choice        # the parent's choice for both halves
    settings = stream_settings(a, s, W, choice)
    kr = pair = None
    if ks["dynamic"]:
        from sfsc_refine.k_selection import pair as kp
        ao = os.path.abspath(out)                             # absolute: kratchet runs RELION inside its own work folders
        pair = kp.HalfPair(os.path.join(ao, "kr_sync"), HALF_NAME[h], log=log, log_file=log_file).start()
        kr = krm.KRatchet(os.path.join(ao, f"half{h}", "kr"), ks["every"], sel, os.path.join(ao, "relion_work"), None, HALF_NAME[h],
                          pair.sync, D, log=log)
        kr.pair = pair                                        # a wait at a check stops when the other half has stopped
        kr.set_initial(K0, np.asarray(k0rec["j"]), np.asarray(k0rec["f"]), dict(k0rec["extra"]))
        if choice.turns:
            kr.turn = pair.gpu_turn()
    log(f"[{half_label(h)}] {len(sel)} particles loaded in {time.time() - t0:.0f} s; passes (K {K0}"
        + (f", Dynamic K between halves every {ks['every']} accepted steps" if kr is not None else ", fixed")
        + ", code stream, weight volumes; " + choice.text() + ")")
    R, tau, info = tf.passes(P, np.ones((D,) * 3, dtype=np.float32), R_all[sel], tau_all[sel], os.path.join(out, f"half{h}"), K0,
                             cap=int(a.get("cap", 3000)), max_passes=int(a.get("max_passes", 3)), log=log, recenter=True,
                             variant=dict(FAST_VARIANT), code="stream", k_update=kr, settings=settings)
    info = dict(n=int(len(sel)), seconds=round(time.time() - t0, 1), info=info)
    import resource
    info["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)   # KiB on Linux
    log(f"[{half_label(h)}] peak memory {info['peak_rss_gb']} GB ({len(sel)} particles, box {D})")
    if kr is not None:
        kr.finish(R, tau)                                       # this half's final poses, for the other half's remaining checks
        pair.close("done")
        info.update(K_end=int(kr.K), k_ratchet=kr.state())
        if getattr(kr, "turn", None) is not None:
            info["gpu_turns"] = dict(turns=kr.turn.turns, waited_s=round(kr.turn.waited, 1))
    return sel, R, tau, info


def child(a):
    """--_child h: one half of a Dynamic-K run (started by the parent below); result in <o>/half<h>/result.npz + result.json."""
    out, h = a["o"], int(a["_child"])
    logf = open(os.path.join(out, f"run_half{h}.out"), "a")
    from sfsc_refine.utils import progress                     # <o>/progress.log, <o>/progress/half_<h>.json, README.md, figures
    prog = progress.Tracker(out, run_dir=out, arm=half_label(h), cap=int(a.get("cap", 3000)), stop_rel=FAST_VARIANT["stop_rel"])

    def log(*m):
        s = " ".join(str(x) for x in m)
        s = s if s.startswith(f"[{half_label(h)}]") else f"[{half_label(h)}] " + s
        print(s, flush=True)
        logf.write(s + "\n"); logf.flush()
        prog.line(s)
    with prog:
        k0 = json.load(open(os.path.join(out, "k0.json")))
        sel, R, tau, info = run_one_half(a, out, h, int(k0["K0"]), k0, settings(a), log,
                                         log_file=os.path.abspath(os.path.join(out, f"run_half{h}.out")))
        d = os.path.join(out, f"half{h}")
        np.savez(os.path.join(d, "result.tmp.npz"), sel=sel, R=np.asarray(R), tau=np.asarray(tau))
        os.replace(os.path.join(d, "result.tmp.npz"), os.path.join(d, "result.npz"))
        json.dump(info, open(os.path.join(d, "result.json"), "w"), indent=1, default=str)
        log("[done]")


def run_children(a, out, log):
    """Both halves at once (each waits for the other at every check); if one fails, the other (and what it started) is stopped."""
    procs = {}
    for h in (1, 2):
        cmd = [sys.executable, "-m", "sfsc_refine.relion.external_job"] + sys.argv[1:] + ["--_child", str(h)]
        procs[h] = subprocess.Popen(cmd, stdout=open(os.path.join(out, f"stdout_half{h}.txt"), "w"), stderr=subprocess.STDOUT,
                                    start_new_session=True)     # its own process group: stopped as a group, nothing else touched
        log(f"[parent] {half_label(h)}: process {procs[h].pid}")
    rc = {}
    seen, said, looked = {}, 0.0, 0.0
    while len(rc) < 2:
        if time.time() - looked >= 60:                         # each half's state into run.out (RELION's GUI shows it): when
            looked = time.time()                               # a half's status changes, else every 10 min
            try:
                from sfsc_refine.utils import progress
                arms = {d["key"]: d for d in progress.load(out) if d.get("live")}
                st = {k: d["status"] for k, d in arms.items()}
                if arms and (st != seen or time.time() - said >= 600):
                    log(f"[progress {time.strftime('%H:%M')}] " + "; ".join(f"{k}: {progress.status_text(d)}" for k, d in sorted(arms.items())))
                    seen, said = st, time.time()
            except Exception as e:                             # noqa: BLE001 (the summary never stops the job)
                log(f"[progress] summary not written, and not tried again: {e!r}")
                looked = float("inf")
        for h, p in procs.items():
            if h not in rc and p.poll() is not None:
                rc[h] = p.returncode
                log(f"[parent] {half_label(h)} ended, exit {rc[h]}")
                if rc[h] != 0:
                    for g, q in procs.items():
                        if g not in rc and q.poll() is None:
                            log(f"[parent] stopping {half_label(g)} (process group {q.pid}): {half_label(h)} failed")
                            os.killpg(q.pid, signal.SIGTERM)
        time.sleep(2)
    if any(v != 0 for v in rc.values()):
        tails = "".join(f"\n--- {half_label(h)} (last lines of stdout_half{h}.txt) ---\n"
                        + "".join(open(os.path.join(out, f"stdout_half{h}.txt")).readlines()[-15:]) for h in (1, 2))
        raise RuntimeError(f"a half failed: exits {rc}{tails}")


def clear_stale_locks(out, log):
    """Before the halves start, no process can hold a check's lock: a lock with no result left by an earlier, stopped attempt would make
    both halves wait for 4 h. Only kr_sync/K_<seq>.lock files without K_<seq>.json are removed."""
    sync = os.path.join(out, "kr_sync")
    if not os.path.isdir(sync):
        return
    for f in sorted(os.listdir(sync)):
        if f.startswith("K_") and f.endswith(".lock") and not os.path.exists(os.path.join(sync, f[:-5] + ".json")):
            os.remove(os.path.join(sync, f))
            log(f"[parent] removed a stale lock from an earlier attempt: kr_sync/{f}")


@program
def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    a = args_of(sys.argv[1:])
    if "_child" in a:                         # the labels are renamed in settings(); the parent logs the notes
        return child(a)
    out = a["o"]
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "run.out"), "a")

    def log(*m):
        s = " ".join(str(x) for x in m)
        print(s, flush=True)
        logf.write(s + "\n"); logf.flush()
    for f in ("RELION_JOB_EXIT_SUCCESS", "RELION_JOB_EXIT_FAILURE"):
        if os.path.exists(os.path.join(out, f)):
            os.remove(os.path.join(out, f))
    rec = dict(started=time.strftime("%F %T"), argv=sys.argv, cwd=os.getcwd())
    try:
        check_labels(a, log)                                    # a misspelt label stops the job (RELION_JOB_EXIT_FAILURE)
        a = rename_labels(a, log)                               # old label names (--k0, --k_update) as the new ones
        from sfsc_refine.io import relion5 as rio
        ps = rio.Rel5Particles(a["in_parts"], project_dir=os.getcwd())
        is3d, pre = ps.is_3d_premultiplied()
        if not (is3d and pre):
            raise UserError("needs 3D CTF-premultiplied pseudo-subtomograms (Extract subtomos with 3D output, not 2D stacks)")
        px, s = ps.pixel_size(), ps.box()
        D = s + 1
        halves = ps.halves()
        R_all, tau_all = ps.poses()
        R_out, tau_out = R_all.copy(), tau_all.copy()
        ks = settings(a)
        log(f"[in] {ps.n} particles, box {s} -> ours {D}, {px} A/px, halves {np.bincount(halves)[1:].tolist()}; K settings {ks}")
        nh = max(int((halves == 1).sum()), int((halves == 2).sum()))
        need = ram_need_gb(nh, D, s, int(a.get("max_passes", 3))) * (2 if ks["dynamic"] else 1)
        avail, margin = mem_available_gb(), float(a.get("ram_margin", 26))
        log(f"[ram] the halves' arrays need ~{need:.1f} GB ({'both halves at once' if ks['dynamic'] else 'one half at a time'}); "
            f"available {avail:.1f} GB; kept free {margin:.0f} GB")
        if not (avail - need >= margin):
            raise UserError(f"not enough memory: need ~{need:.1f} GB + {margin:.0f} GB free, available {avail:.1f} GB")
        rec.update(px=px, relion_box=s, box=D, k_settings=ks, ram_need_gb=round(need, 1))
        from sfsc_refine import plan as pl                      # batches, cache, turns: <o>/run_plan.json (the halves read it)
        problem = pl.Problem(nh, D, wvol_box=s, together=ks["dynamic"], host_float32=True)
        choice = run_choice(a, ks, problem, log=log)
        json.dump(dict(code=choice.code, turns=choice.turns, gbatch=choice.gbatch, sbatch=choice.sbatch, cache_gb=choice.cache_gb,
                       source=choice.source), open(os.path.join(out, "run_plan.json"), "w"), indent=1)
        pl.record(out, problem, choice, log=log)
        rec.update(run_choice=dict(code=choice.code, turns=choice.turns, gbatch=choice.gbatch, sbatch=choice.sbatch,
                                   cache_gb=choice.cache_gb, source=choice.source))
        if "k" in a:
            K, kinfo = int(a["k"]), dict(K=int(a["k"]), rule="--k")
        else:                                                   # starting K between halves (kratchet.gold_k0), cached in <o>/k0ab.json
            rw = make_relion_work(ps, out)
            A, B = ({"idx": np.where(halves == h)[0], "R": R_all[halves == h], "tau": tau_all[halves == h]} for h in (1, 2))
            K, j0, f0, ex0 = krm.gold_k0(os.path.abspath(os.path.join(out, "k0ab.json")), os.path.abspath(os.path.join(out, "k0ab_work")), A, B, rw, None, D,
                                         log=log)
            kinfo = dict(ex0, K=int(K), source="half 1 against half 2 at the input poses (kratchet.gold_k0)")
        log(f"[K] K0 {K}: {kinfo}")
        rec.update(K=K, K_info=kinfo)
        rec["halves"] = {}
        if ks["dynamic"]:
            if not (ks["k0"] == "ab" and "halves" not in a):
                raise UserError("Dynamic K between halves needs both halves and the starting K between halves")
            json.dump(dict(K0=int(K), j=[int(x) for x in j0], f=[float(x) for x in f0], extra=ex0),
                      open(os.path.join(out, "k0.json"), "w"), default=str)
            clear_stale_locks(out, log)
            run_children(a, out, log)
            for h in (1, 2):
                z = np.load(os.path.join(out, f"half{h}", "result.npz"))
                R_out[z["sel"]], tau_out[z["sel"]] = z["R"], z["tau"]
                rec["halves"][h] = json.load(open(os.path.join(out, f"half{h}", "result.json")))
        else:
            for h in [int(x) for x in a.get("halves", "1,2").split(",")]:
                sel, R, tau, info = run_one_half(a, out, h, K, None, ks, log, choice=choice)
                R_out[sel], tau_out[sel] = R, tau
                rec["halves"][h] = info
        star_out = os.path.join(out, "particles.star")
        ps.write(star_out, R_out, tau_out)
        nodes = [(star_out, "ParticleGroupMetadata.star.relion")]
        opt_in = a.get("opt_set") or os.path.join(os.path.dirname(a["in_parts"]), "optimisation_set.star")
        if os.path.exists(opt_in):
            opt_out = os.path.join(out, "optimisation_set.star")
            rio.write_optimisation_set(opt_in, star_out, opt_out)
            nodes.append((opt_out, "TomoOptimisationSet.star.relion"))
        rio.write_star(os.path.join(out, "RELION_OUTPUT_NODES.star"),
                       [dict(name="output_nodes", kind="table", cols=["rlnPipeLineNodeName", "rlnPipeLineNodeTypeLabel"],
                             rows=[[n, t] for n, t in nodes])])
        try:
            from sfsc_refine.utils import provenance as provenance
            rec["git"] = provenance.git_state() if hasattr(provenance, "git_state") else None
        except Exception as e:                                  # the record is informative; it must not fail the job
            rec["git"] = f"unavailable: {e}"
        rec["finished"] = time.strftime("%F %T")
        json.dump(rec, open(os.path.join(out, "ours_external.json"), "w"), indent=1, default=str)
        open(os.path.join(out, "RELION_JOB_EXIT_SUCCESS"), "w").close()
        log("[done]", star_out)
    except Exception as e:                                      # a user's error as its message; anything else with its traceback
        err = f"error: {e}\n" if isinstance(e, UserError) else traceback.format_exc()
        open(os.path.join(out, "run.err"), "a").write(err)
        log(err)
        open(os.path.join(out, "RELION_JOB_EXIT_FAILURE"), "w").close()
        sys.exit(1)


if __name__ == "__main__":
    main()
