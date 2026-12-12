#!/usr/bin/env python3
"""Alignment with shifts in passes: re-centring between passes, and the restart-from-best rule.

`passes` runs the optimiser (`objective.gpu` or `objective.stream`, selected by `code`) on shells 1-K from poses (R0, tau0), in
passes with whole-voxel re-centring of the particles between them:
  pass 1       the run with variant BUGS (`optimise.trans_align`) + translation on shells 1-K from (R0, tau0); then, while the
               largest integer part of d_i = R_i tau_i is non-zero and fewer than max_passes have run: shift the raw particles by
               d_int = round(R_i tau_i) (so that the box-centred spheres sit on the structure), keep the remainder tau_i - R_i^T
               d_int, and run again from (R, remainder).
  returns      the poses, the shifts relative to the ORIGINAL particles (tau_total_i = tau_i + R_i^T D_i, D_i the accumulated raw
               shift), and a log per pass. A raw shift d = R tau undoes a reference-frame shift tau.
  variant      switches of the objective on top of BUGS + translation (grad_fields, step_rule, stop_rel: `real_data.FAST_VARIANT`)
  code         "gpu" | "stream": the objective module (`objective.gpu`, particles held on the GPU; `objective.stream`, particles
               streamed to it in batches)
  k_update     None (K fixed) or Dynamic K (`k_selection.kratchet.KRatchet`): each pass starts at its current K
  settings     `objective.settings.RunSettings` (None: the defaults): batch sizes, weight volumes, wedge half angle, host_float32;
               each pass runs on it with that pass's shells 1..K

Also in this module
  run_pass            one pass: runs the objective on the settings with shells 1..K (the running objective names itself to the K
                      ratchet, so a rise of K inside the pass changes its shells), and releases GPU memory and the ratchet's hooks
                      afterwards
  restart_pick        at the end of a pass, with the K ratchet's restart_best: the state this half continues from, by the
                      keep-best rule over the pass's own checks (RB_WINDOW, RB_FALL)
  fingerprint         the text that a checkpoint of `passes` must match to be resumed
  roll_volumes_f32    exact whole-voxel re-centring in float32 on the host (RunSettings.host_float32; code "stream" only)
  code_of_checkpoint  the objective ("gpu" | "stream") that a half's existing checkpoints were made with, or None (plan.choose
                      keeps it, so that the half resumes)
"""
import os
import time

import numpy as np

from sfsc_refine.objective.settings import RunSettings, guard
from sfsc_refine.optimise import trans_align as ta

# RunSettings.host_float32 True keeps the particles float32 on the host (code="stream" only): no float64 copy of the whole set in
# passes(), and the whole-voxel re-centring by exact rolls in float32 (roll_volumes_f32). The streamed objective already casts each
# batch to float64 on the GPU, so with float32 input and no re-centring the poses are the same as with False. Set by
# `relion.external_job`; False (the default) leaves every other caller unchanged.


def roll_volumes_f32(P, d, out=None):
    """trans_align.shift_volumes for whole-voxel shifts d (n, 3), exactly, as float32: f_i(x - d_i) = np.roll(f_i, d_i) on the array
    axes. out=None writes a new array (the caller's P is never changed); out=P shifts in place."""
    d = np.asarray(d, dtype=np.float64)
    di = np.rint(d).astype(np.int64)
    assert np.array_equal(di, d), "roll_volumes_f32: whole-voxel shifts only"
    if out is None:
        out = np.empty(np.shape(P), dtype=np.float32)
    assert out.dtype == np.float32 and out.shape == np.shape(P)
    for i in range(len(P)):
        if out is not P or di[i].any():
            out[i] = np.roll(P[i], tuple(int(x) for x in di[i]), axis=(0, 1, 2))
    return out


def code_of_checkpoint(outdir):
    """The objective named by the checkpoints in a half's folder: passes_ckpt.npz ("|code-gpu" / "|code-stream" in its
    fingerprint), else the latest pass<k>/ckpt.npz ("sfsc_gpu|" / "sfsc_stream|"); None when there is none or it cannot be read."""
    import re
    outdir = str(outdir)
    cands = [os.path.join(outdir, "passes_ckpt.npz")]
    ks = sorted(int(m.group(1)) for m in (re.fullmatch(r"pass(\d+)", f) for f in (os.listdir(outdir) if os.path.isdir(outdir) else []))
                if m)
    cands += [os.path.join(outdir, f"pass{k}", "ckpt.npz") for k in reversed(ks)]
    for f in cands:
        if not os.path.exists(f):
            continue
        try:
            fp = str(np.load(f, allow_pickle=False)["_fingerprint"])
        except Exception:                             # noqa: BLE001 (unreadable: as if absent)
            continue
        m = re.search(r"\|code-(gpu|stream)\b", fp) or re.match(r"sfsc_(gpu|stream)\|", fp)
        if m:
            return m.group(1)
    return None


def restart_setting(d, restart_best):
    """The restart setting of one half's folder d (restarts by default since 12 Dec 2026): an unfinished half keeps the setting it
    started with. Recorded in d/restart_setting.json; a half begun before the record existed (a checkpoint, no record) ran with
    restarts only if its first invocation's command line (d/provenance.json) had --restart-best. A different setting stops the
    program with the option to give; otherwise the setting is recorded."""
    import json
    from pathlib import Path
    from sfsc_refine.utils.errors import UserError
    d = Path(d)
    f, was = d / "restart_setting.json", None
    if f.exists():
        was = bool(json.load(open(f))["restart_best"])
    elif (d / "passes_ckpt.npz").exists() or any(d.glob("pass*/ckpt.npz")):
        cmd = json.load(open(d / "provenance.json")).get("command", "") if (d / "provenance.json").exists() else ""
        was = "--restart-best" in cmd.split()
    if was is not None and was != bool(restart_best):
        raise UserError(f"{d}: this half started {'with' if was else 'without'} restarts; resume it with "
                        f"{'--restart-best' if was else '--no-restart-best'}")
    d.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(dict(restart_best=bool(restart_best))))


def run_pass(P, mask, R0, tau0, outdir, K, cap, variant, code, log=print, ckpt=None, k_update=None, settings=None):
    import importlib
    if code not in ("gpu", "stream"):
        raise ValueError(f"code {code}: gpu or stream")
    sf = importlib.import_module(f"sfsc_refine.objective.{code}")
    settings = (RunSettings() if settings is None else settings).with_shells(K)   # this pass's shells 1..K
    turn = getattr(k_update, "turn", None)             # this half's GPU turn (kratchet.GpuTurn) for the whole pass
    if turn is not None:
        turn.acquire()
    try:
        # with Dynamic K the run names its objective to the ratchet, so a rise of K inside the pass sets that objective's shells
        kw = {} if k_update is None else dict(k_update=k_update)
        R, val, best, k, tau = sf.run(P, mask, R0, str(outdir), maxIter=cap, log=log,
                                      variant=dict(ta.BUGS, translation=True, **(variant or {})),
                                      tau_start=tau0, return_tau=True, ckpt=ckpt, settings=settings, **kw)
    finally:
        if k_update is not None:                       # drop the hooks, which hold this pass's objective
            k_update.gpu_release = k_update.gpu_rebuild = None
            k_update.objective = None
        if turn is not None:                           # free this half's GPU memory, then the other half's turn
            import gc
            import cupy as cp
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            turn.release()
    out = dict(K=int(K), accepted=int(k), evaluations=len(val) - 1, J_start=float(val[0]), J_end=float(max(val)))
    if k_update is not None:                           # the K this pass ended with (J_end is on those shells)
        out["K_end"] = int(k_update.K)
    return R, tau, out


# restart_pick: the window (number of consecutive checks) whose median crossing is a candidate. In a replay of 205 recorded
# passes, a fall threshold of 0.3 with a window of 3 checks rewound none and recovered 51 (window 5: 41).
RB_WINDOW = 3
# restart only when the last window's median lies more than this many RELION shells below the pass's best (keep-best tolerance)
RB_FALL = 0.3


def restart_pick(kr, ps, R, tau, start, outdir, log=print):
    """At the end of pass ps, the state this half continues from, by the keep-best rule over its own
    checks of the pass: candidates = each window's median check (median of RB_WINDOW consecutive first 0.143 crossings of the
    between-halves checks; the median's check, the latest on ties) and the pass start; kept = the largest crossing, the earlier on
    ties. Fewer than RB_WINDOW checks in the pass: the pass's end state. Restores the kept poses and K (and weights) into kr; the pass's end state is written to
    <pass>/last_state.npz. Returns (R, tau, record)."""
    import statistics
    qs = sorted(q for q, s_ in kr.snaps.items() if s_["pass_"] == ps)
    np.savez(os.path.join(str(outdir), "last_state.npz"), R=np.asarray(R), tau=np.asarray(tau), K=int(kr.K))
    rec = dict(pass_=ps, checks=qs, x_checks=[float(kr.xs[q]) for q in qs], x_start=start.get("x"), K_last=int(kr.K))
    if len(qs) < RB_WINDOW:
        rec.update(kept="last", reason=f"{len(qs)} checks in this pass, fewer than {RB_WINDOW}",
                   x_kept=float(kr.xs[qs[-1]]) if qs else start.get("x"), K_kept=int(kr.K))
        kr.restarts.append(rec)
        log(f"[restart-best] pass {ps}: {len(qs)} checks, fewer than {RB_WINDOW}: the pass's end state kept")
        return R, tau, rec
    cands = [] if start.get("x") is None else [(float(start["x"]), -1, "start")]
    for i in range(RB_WINDOW - 1, len(qs)):
        win = qs[i - RB_WINDOW + 1:i + 1]
        m = statistics.median(kr.xs[q] for q in win)
        k = max(q for q in win if kr.xs[q] == m)
        cands.append((float(m), qs.index(k), k))
    best = max(cands, key=lambda c: (c[0], -c[1]))
    last_med = cands[-1][0]                            # the median of the pass's last RB_WINDOW checks
    if best[0] - last_med <= RB_FALL:                  # in a pass still rising the median lags the last check by
        rec.update(kept="last", reason=f"no fall: best median {best[0]:.2f} - last median {last_med:.2f} <= {RB_FALL}",   # ~2 checks,
                   x_kept=float(kr.xs[qs[-1]]), x_best_median=best[0], x_last_median=last_med, K_kept=int(kr.K))   # so the end stays
        kr.restarts.append(rec)
        log(f"[restart-best] pass {ps}: no fall (best median {best[0]:.2f}, last median {last_med:.2f} RELION shells): the pass's end state kept")
        return R, tau, rec
    src = start if best[2] == "start" else kr.snaps[best[2]]
    R, tau = np.array(src["R"], copy=True), np.array(src["tau"], copy=True)
    kr.K = int(src["K"])
    kr.apply()
    rec.update(kept=best[2], x_kept=best[0], x_last_median=last_med, K_kept=int(kr.K))
    kr.restarts.append(rec)
    log(f"[restart-best] pass {ps}: kept {'the pass start' if best[2] == 'start' else 'check ' + str(best[2])} (median crossing {best[0]:.2f} "
        f"RELION shells; last check {kr.xs[qs[-1]]:.2f}); K {rec['K_last']} -> {kr.K}")
    return R, tau, rec


def fingerprint(n, K, cap, max_passes, recenter, R0, variant, code, k_update=None, restart_best=False, host_float32=False):
    """The text a checkpoint of `passes` must match to be resumed ("hostf32": a checkpoint of the float64 host path is not resumed
    by the float32 one, and the reverse). It keeps the form of the earlier versions, which also had a Fourier crop ("crop") and
    the CPU objective, so that their checkpoints of the same run still resume."""
    return (f"passes_fast|n{n}|K{K}|cap{cap}|mp{max_passes}|rc{recenter}|R0 {round(float(np.asarray(R0, dtype=np.float64).sum()), 9)}"
            f"|{sorted((variant or {}).items(), key=str)}|cropNone|code-{code}"
            + ("" if k_update is None else k_update.fingerprint) + ("|restart-best" if restart_best else "")
            + ("|hostf32" if host_float32 else ""))


def passes(P, mask, R0, tau0, outdir, K, *, code, cap=3000, max_passes=3, log=print, recenter=True, variant=None, k_update=None,
           settings=None):
    """The loop of re-centred passes (module docstring), each pass on the objective `code` with `settings` (RunSettings; None:
    the defaults); checkpoints in outdir. Returns (R, tau_total in voxels, info)."""
    import json
    import cupy as cp
    from sfsc_refine.optimise import checkpoint as ckpt_mod
    from sfsc_refine.objective import gpu as sg
    if code not in ("gpu", "stream"):
        raise ValueError(f"code {code}: gpu or stream")
    settings = RunSettings() if settings is None else settings
    host_float32 = bool(settings.host_float32)
    shift = sg.shift_volumes_gpu
    if host_float32:                                  # float32 on the host, exact whole-voxel rolls
        if code != "stream":
            raise ValueError("host_float32: code=stream only")
        P = np.asarray(P, dtype=np.float32)           # no copy when the caller's array is float32 (relion.external_job.load_half)
        shift = roll_volumes_f32
    else:
        P = np.asarray(P, dtype=np.float64)
    n, D = len(P), P.shape[-1]
    R = np.asarray(R0, dtype=np.float64).copy()
    tau = np.zeros((n, 3)) if tau0 is None else np.asarray(tau0, dtype=np.float64).copy()
    Dacc = np.zeros((n, 3))
    Pc = P
    info = []
    pfile = os.path.join(str(outdir), "passes_ckpt.npz")
    rb = k_update is not None and bool(getattr(k_update, "restart_best", False))    # each pass from its best state
    pfp = fingerprint(n, K, cap, max_passes, recenter, R, variant, code, k_update, rb, host_float32)
    x_prev = k_update.xs.get(0) if rb else None        # the first pass's start candidate: the crossing at the start poses
    start_state, rec_rb = None, None
    os.makedirs(str(outdir), exist_ok=True)
    pc = ckpt_mod.load(pfile, pfp)
    first = 1
    if pc is not None:
        R, tau, Dacc, info, first = pc["R"], pc["tau"], pc["Dacc"], json.loads(str(pc["info"])), int(pc["next_pass"])
        if k_update is not None and pc.get("kr") is not None:   # the ratchet as it was after the last finished pass
            k_update.restore(json.loads(str(pc["kr"])))
        if int(pc["finished"]):
            log(f"[fast] passes finished before ({len(info)} passes): returned as saved")
            return R, tau + np.einsum("nji,nj->ni", R, Dacc), info
        Pc = shift(P, Dacc) if np.abs(Dacc).sum() else P
        log(f"[fast] resumed before pass {first}")

    def keep(next_pass, finished):
        ckpt_mod.save(pfile, pfp, R=R, tau=tau, Dacc=Dacc, info=np.asarray(json.dumps(info, default=float)), next_pass=next_pass,
                      finished=int(finished), **({} if k_update is None else dict(kr=np.asarray(json.dumps(k_update.state())))))
    for ps in range(first, max_passes + 1):
        t0 = time.time()
        d = os.path.join(str(outdir), f"pass{ps}")
        os.makedirs(d, exist_ok=True)
        if k_update is not None:                       # this pass starts at the ratchet's K (never lower)
            K = int(k_update.K)
            k_update.Dacc = Dacc.copy()
            k_update.where = (ps, 0)
            if rb:                                     # the pass start, a candidate for the state to continue from
                start_state = dict(R=R.copy(), tau=tau.copy(), K=int(k_update.K), x=x_prev)
        R, tau, inf = run_pass(Pc, mask, R, tau, d, K, cap, variant, code, log=log, ckpt=os.path.join(d, "ckpt.npz"), k_update=k_update,
                               settings=settings)
        if rb:                                         # continue (or end) from the best state of this pass
            R, tau, rec_rb = restart_pick(k_update, ps, R, tau, start_state, d, log)
            x_prev = rec_rb["x_kept"]
        cp.get_default_memory_pool().free_all_blocks()
        draw = np.einsum("nij,nj->ni", R, tau)
        dint = np.round(draw)
        inf.update(pass_=ps, minutes=(time.time() - t0) / 60, max_abs_raw_shift=float(np.abs(draw).max()),
                   n_recentred=int((np.abs(dint) > 0).any(1).sum()), box=int(D))
        if rb:
            inf["restart_best"] = rec_rb
        info.append(inf)
        log(f"[fast] pass {ps}: K {K}, box {D}, {inf['accepted']} accepted; largest raw shift {inf['max_abs_raw_shift']:.2f} vox; "
            f"{inf['n_recentred']} particles to re-centre [{inf['minutes']:.1f} min]")
        if not recenter or not (np.abs(dint) > 0).any() or ps == max_passes:
            keep(ps + 1, True)
            break
        Pc = shift(Pc, dint, out=Pc) if (host_float32 and Pc is not P) else shift(Pc, dint)   # in place once Pc is a copy
        Dacc += dint
        tau = tau - np.einsum("nji,nj->ni", R, dint)
        keep(ps + 1, False)
    return R, tau + np.einsum("nji,nj->ni", R, Dacc), info


guard(__import__("sys").modules[__name__])   # the old module settings raise (objective.settings.MOVED)
