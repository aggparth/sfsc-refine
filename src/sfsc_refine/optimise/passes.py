#!/usr/bin/env python3
"""Alignment with shifts in passes: re-centring between passes, optional Fourier cropping, and the restart-from-best rule.

`passes` runs the optimiser (`objective.fast`, `objective.gpu` or `objective.stream`, selected by `code`) on shells 1-K from poses
(R0, tau0), in passes with whole-voxel re-centring of the particles between them:
  pass 1       the run with variant BUGS (`optimise.trans_align`) + translation on shells 1-K from (R0, tau0); then, while the
               largest integer part of d_i = R_i tau_i is non-zero and fewer than max_passes have run: shift the raw particles by
               d_int = round(R_i tau_i) (so that the box-centred spheres sit on the structure), keep the remainder tau_i - R_i^T
               d_int, and run again from (R, remainder).
  returns      the poses, the shifts relative to the ORIGINAL particles (tau_total_i = tau_i + R_i^T D_i, D_i the accumulated raw
               shift), and a log per pass. A raw shift d = R tau undoes a reference-frame shift tau.
  variant      switches of `objective.fast.VARIANT` on top of BUGS + translation (grad_fields, transform, step_rule, stop_rel)
  crop_margin  None | m: every pass runs on particles Fourier-cropped to the box D' = min(D, 2 (K + m) + 1)
               (`geometry.crop.crop_volume`: the central D'^3 of the centred transform; shell k stays the same frequency, the
               voxel grows by D / D'). Inside the pass the shifts are in cropped voxels, tau' = tau D'/D; the first shift step is
               alpha_t0 D'/D (the same length); the soft sphere's edge is 4 D'/D voxels (the same sphere). Re-centring between
               passes is done on the full-size particles by whole full-size voxels, and the crop is taken again. A check of the
               cropped objective against the full one found |dJ| / J < 1e-4 from m = 10. `code` "gpu" and "stream" allow no crop.
  code         "fast" | "gpu" | "stream": the objective module; "gpu" and "stream" also allow shell weights (shell_w) and the K
               ratchet (k_update, `k_selection.kratchet`), but no crop, symmetry or soft poses.

Also in this module
  run_pass            one pass: sets the objective's SHELLS (and SHELL_W) for the call, runs it, and releases GPU memory and the
                      ratchet's hooks afterwards
  restart_pick        at the end of a pass, with the K ratchet's restart_best: the state this half continues from, by the
                      keep-best rule over the pass's own checks (RB_WINDOW, RB_FALL)
  roll_volumes_f32, HOST_FLOAT32   exact whole-voxel re-centring in float32 on the host (code "stream" only)
  crop_box            the cropped box size for K and a margin

Was: trans_fast.py.
"""
import os
import time

import numpy as np

from sfsc_refine.optimise import trans_align as ta

# True keeps the particles float32 on the host (code="stream" only): no float64 copy of the whole set in passes(), and the
# whole-voxel re-centring by exact rolls in float32 (roll_volumes_f32). The streamed objective already casts each batch to float64
# on the GPU, so with float32 input and no re-centring the poses are the same as with False. Set by `relion.external_job`;
# False (the default) leaves every other caller unchanged.
HOST_FLOAT32 = False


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


def crop_box(D, K, margin):
    return D if margin is None else min(D, 2 * (int(K) + int(margin)) + 1)


def run_pass(P, mask, R0, tau0, outdir, K, cap, variant, log=print, ckpt=None, sphere_width=None, alpha_t0=None, sym=None, sym_noise="copies", prior=None, shift_ctl=None, soft=None, code="fast", shell_w=None, k_update=None):
    import importlib
    sf = importlib.import_module({"gpu": "sfsc_refine.objective.gpu", "stream": "sfsc_refine.objective.stream"}.get(code, "sfsc_refine.objective.fast"))   # by `code`
    assert shell_w is None or code in ("gpu", "stream"), "shell weights (M50) only on --code=gpu / stream"
    old = sf.SHELLS
    sf.SHELLS = (1, K + 1)
    old_w = getattr(sf, "SHELL_W", None)
    if shell_w is not None:
        sf.SHELL_W = np.asarray(shell_w, dtype=np.float64)
    turn = getattr(k_update, "turn", None)             # this half's GPU turn (kratchet.GpuTurn) for the whole pass
    if turn is not None:
        turn.acquire()
    try:
        kw = {} if alpha_t0 is None else dict(alpha_t0=alpha_t0)
        if k_update is not None:                       # the K ratchet (objective.gpu / stream only)
            assert code in ("gpu", "stream"), "the K ratchet (M51) only on --code=gpu / stream"
            kw["k_update"] = k_update
        R, val, best, k, tau = sf.run(P, mask, R0, str(outdir), maxIter=cap, log=log, variant=dict(ta.BUGS, translation=True, **(variant or {})),
                                      tau_start=tau0, return_tau=True, ckpt=ckpt, sphere_width=sphere_width, sym=sym, sym_noise=sym_noise, prior=prior, shift_ctl=shift_ctl, soft=soft, **kw)
    finally:
        sf.SHELLS = old
        if shell_w is not None:
            sf.SHELL_W = old_w
        if k_update is not None:                       # drop the hooks, which hold this pass's objective
            k_update.gpu_release = k_update.gpu_rebuild = None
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
    kr.K, kr.w = int(src["K"]), (None if src["w"] is None else np.array(src["w"], copy=True))
    kr.apply()
    rec.update(kept=best[2], x_kept=best[0], x_last_median=last_med, K_kept=int(kr.K))
    kr.restarts.append(rec)
    log(f"[restart-best] pass {ps}: kept {'the pass start' if best[2] == 'start' else 'check ' + str(best[2])} (median crossing {best[0]:.2f} "
        f"RELION shells; last check {kr.xs[qs[-1]]:.2f}); K {rec['K_last']} -> {kr.K}")
    return R, tau, rec


def passes(P, mask, R0, tau0, outdir, K, cap=3000, max_passes=3, log=print, recenter=True, variant=None, crop_margin=None, sym=None, sym_noise="copies", prior=None, shift_ctl=None, soft=None, code="fast", shell_w=None, k_update=None):
    """The loop of re-centred passes (module docstring), each pass on the objective `code` and, with crop_margin, on the cropped
    box; checkpoints in outdir. Returns (R, tau_total in full-size voxels, info).
    sym: a point-group object passed to objective.fast.run; the per-particle re-centring is unchanged (it moves each particle's
    integer shift into its volume, so the total shift and the objective are the same).
    soft: None or dict(L, s_deg, blur, beta): objective.fast's soft poses in every pass (beta "auto" is calibrated again at the
    start of each pass and kept in that pass's soft_calibration.json).
    prior: None or dict(s_r_deg, s_t_vox, lam): objective.fast's pose prior around the START of this call
    (R0, tau0 as total shifts); in pass k the shift anchor is put into the pass's frame, tau0 - R_k^T Dacc (R_k the rotations at the
    pass start; exact at the pass start, second order in the rotation change within it); with a crop, shifts and s_t scale by D'/D."""
    import json
    import cupy as cp
    from sfsc_refine.optimise import checkpoint as ckpt_mod
    from sfsc_refine.geometry import crop as cc
    from sfsc_refine.objective import fast as sf
    assert code in ("fast", "gpu", "stream"), code
    if code in ("gpu", "stream"):                         # objective.gpu / objective.stream: no crop, symmetry or soft poses
        assert crop_margin is None and (sym is None or sym.order == 1) and soft is None, "--code=gpu: no crop, symmetry or soft poses"
        from sfsc_refine.objective import gpu as sg
        shift = sg.shift_volumes_gpu
    else:
        shift = ta.shift_volumes
    if HOST_FLOAT32:                                  # float32 on the host, exact whole-voxel rolls
        assert code == "stream" and crop_margin is None, "HOST_FLOAT32: code=stream only, no crop"
        P = np.asarray(P, dtype=np.float32)           # no copy when the caller's array is float32 (ours_external.load_half)
        shift = roll_volumes_f32
    else:
        P = np.asarray(P, dtype=np.float64)
    n, D = len(P), P.shape[-1]
    Dc = crop_box(D, K, crop_margin)
    sc = Dc / D
    R = np.asarray(R0, dtype=np.float64).copy()
    tau = np.zeros((n, 3)) if tau0 is None else np.asarray(tau0, dtype=np.float64).copy()
    Dacc = np.zeros((n, 3))
    Pc = P
    info = []
    pfile = os.path.join(str(outdir), "passes_ckpt.npz")
    R_start0 = np.asarray(R0, dtype=np.float64).copy()
    tau_start0 = np.zeros((len(R_start0), 3)) if tau0 is None else np.asarray(tau0, dtype=np.float64).copy()

    def pass_prior(scale):
        if prior is None:
            return None
        anchor = tau_start0 - np.einsum("nji,nj->ni", R, Dacc)
        return dict(s_r_deg=prior["s_r_deg"], s_t_vox=float(prior["s_t_vox"]) * scale, lam=prior["lam"], R_anchor=R_start0,
                    tau_anchor=anchor * scale)
    pfp = (f"passes_fast|n{n}|K{K}|cap{cap}|mp{max_passes}|rc{recenter}|R0 {round(float(R.sum()), 9)}|{sorted((variant or {}).items(), key=str)}"
           f"|crop{crop_margin}" + ("" if sym is None or sym.order == 1 else f"|sym{sym.name}" + ("" if sym_noise == "copies" else f"|noise-{sym_noise}"))
           + ("" if prior is None else f"|prior{prior['s_r_deg']},{prior['s_t_vox']},{prior['lam']}")
           + ("" if not shift_ctl else f"|shiftctl{sorted(shift_ctl.items())}")
           + ("" if soft is None else f"|soft{sorted(soft.items(), key=str)}")
           + ("" if code == "fast" else f"|code-{code}")
           + ("" if shell_w is None else "|shellw" + ",".join(f"{x:.6g}" for x in np.asarray(shell_w)[:K + 1]))
           + ("" if k_update is None else f"|kr-{k_update.rule}-{k_update.every}-{k_update.saturate}"
              + ("" if getattr(k_update, "stop", "count") == "count" else "-converged")))

    rb = k_update is not None and bool(getattr(k_update, "restart_best", False))    # each pass from its best state
    pfp = pfp + ("|restart-best" if rb else "")
    pfp = pfp + ("|hostf32" if HOST_FLOAT32 else "")     # a checkpoint of the other path is not resumed
    x_prev = k_update.xs.get(0) if rb else None        # the first pass's start candidate: the crossing at the start poses
    start_state, rec_rb = None, None

    def pass_shift_ctl(ps):
        """shift_ctl for pass ps; 'freeze_after_pass': k -> no shift steps in passes after k."""
        if not shift_ctl:
            return None
        sc_ = {k: v for k, v in shift_ctl.items() if k != "freeze_after_pass"}
        if shift_ctl.get("freeze_after_pass") is not None and ps > int(shift_ctl["freeze_after_pass"]):
            sc_["freeze_after"] = 0
        return sc_ or None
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
    if Dc < D:
        log(f"[fast] Fourier crop {D}^3 -> {Dc}^3 (K {K}, margin {crop_margin}); sphere edge {4 * sc:.2f} voxels")
    for ps in range(first, max_passes + 1):
        t0 = time.time()
        d = os.path.join(str(outdir), f"pass{ps}")
        os.makedirs(d, exist_ok=True)
        if Dc < D:
            Pin = np.stack([cc.crop_volume(p, Dc) for p in Pc])
            R, t_c, inf = run_pass(Pin, mask, R, tau * sc, d, K, cap, variant, log=log, ckpt=os.path.join(d, "ckpt.npz"),
                                   sphere_width=4.0 * sc, alpha_t0=sf.ALPHA_T0 * sc, sym=sym, sym_noise=sym_noise, prior=pass_prior(sc), shift_ctl=pass_shift_ctl(ps), soft=soft)
            tau = t_c / sc
            del Pin
        else:
            if k_update is not None:                   # this pass starts at the ratchet's K (never lower), with its weights
                K = int(k_update.K)
                shell_w = None if k_update.w is None else np.asarray(k_update.w)
                k_update.Dacc = Dacc.copy()
                k_update.where = (ps, 0)
                if rb:                                 # the pass start, a candidate for the state to continue from
                    start_state = dict(R=R.copy(), tau=tau.copy(), K=int(k_update.K), x=x_prev,
                                       w=None if k_update.w is None else np.asarray(k_update.w).copy())
            R, tau, inf = run_pass(Pc, mask, R, tau, d, K, cap, variant, log=log, ckpt=os.path.join(d, "ckpt.npz"), sym=sym, sym_noise=sym_noise, prior=pass_prior(1.0), shift_ctl=pass_shift_ctl(ps), soft=soft, code=code, shell_w=shell_w, k_update=k_update)
        if rb and Dc == D:                             # continue (or end) from the best state of this pass
            R, tau, rec_rb = restart_pick(k_update, ps, R, tau, start_state, d, log)
            x_prev = rec_rb["x_kept"]
        cp.get_default_memory_pool().free_all_blocks()
        draw = np.einsum("nij,nj->ni", R, tau)
        dint = np.round(draw)
        inf.update(pass_=ps, minutes=(time.time() - t0) / 60, max_abs_raw_shift=float(np.abs(draw).max()),
                   n_recentred=int((np.abs(dint) > 0).any(1).sum()), box=int(Dc))
        if rb and Dc == D:
            inf["restart_best"] = rec_rb
        info.append(inf)
        log(f"[fast] pass {ps}: K {K}, box {Dc}, {inf['accepted']} accepted; largest raw shift {inf['max_abs_raw_shift']:.2f} vox; "
            f"{inf['n_recentred']} particles to re-centre [{inf['minutes']:.1f} min]")
        if not recenter or not (np.abs(dint) > 0).any() or ps == max_passes:
            keep(ps + 1, True)
            break
        Pc = shift(Pc, dint, out=Pc) if (HOST_FLOAT32 and Pc is not P) else shift(Pc, dint)   # in place once Pc is a copy
        Dacc += dint
        tau = tau - np.einsum("nji,nj->ni", R, dint)
        keep(ps + 1, False)
    return R, tau + np.einsum("nji,nj->ni", R, Dacc), info
