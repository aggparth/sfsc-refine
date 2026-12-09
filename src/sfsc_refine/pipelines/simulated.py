#!/usr/bin/env python3
"""SFSC alignment (ours, plus shifts) of the simulated sets from EMAN2's, RELION's or the global search's poses.

Each half of each simulated protein is started from EMAN2's or RELION's poses of the iteration chosen by relion.iterations
(newest_choice), from the poses of pipelines.global_search, or from identity. It is the counterpart of pipelines.real_data
--start-from=eman2_rc:chosen / relion:chosen for the five simulated proteins.

Per protein c and half h (A = even, B = odd index within the protein):
  start   --start=eman2|relion: the newest start-choice run (relion.iterations) for this set, program and source run whose check
          passed for the protein and which scored all iterations: its pair pick, else this half's own pick; the poses of that
          iteration converted as there (EMAN2: R as its final_R.npy, shifts with the axes reversed, signs +, as is; RELION: as
          relion.baseline imports run_data.star); the mean shift removed (a common shift only moves the map).
          --start=global|global_dk: the poses of pipelines.global_search in the source run (<RUN>/c<c>/<half>/global, or global_dk
          for its Dynamic K mode). --start=identity: R0 = I, tau0 = 0, no source run
  K       k_selection.cutoff.k_of on the half's particles shifted by R0 tau0, at the start poses
  run     optimise.passes.passes from (R0, tau0): translation on, re-centred between passes, at most 3 passes, the accepted-step
          ceiling --cap (3000) per pass; checkpointed, so a stopped half resumes. The objective is objective.gpu (--code=gpu, the
          default; --code=stream: the same with the streamed objective, objective.stream) or objective.fast (--code=fast) with the
          real_data.FAST_VARIANT switches (gradient from the rotated particle, step rule grow, stop_rel 1e-6; no crop)
  saved   <run>/c<c>/<h>/<method>/final_R.npy, final_tau.npy (shifts relative to the original particles), start_R.npy,
          start_tau.npy, particle_index.npy, record.json (with the start's run, iteration and rule), provenance.json (the code of
          the invocation that ran the half; provenance_resume<k>.json for each later invocation that resumed it from its
          checkpoint); align.json rebuilt
          (simulated_eman2.collect)
  methods METHOD maps --start to the folder name: eman2 -> trans_e2rule, relion -> trans_relstart, identity -> trans_fast,
          global -> trans_global, global_dk -> trans_globaldk; suffixes mark the options: _prior, _t1, _t3 (shift switches),
          the K options (_nmfix, _nmsep, _nmcomb, _k0ab, _creo, _crab), _rb (--restart-best), and _gpu for --code=gpu
Nothing here uses the true poses.

K options (need --code=gpu and --relion-work=RUN, whose c<k>/relion_average holds RELION's inputs): --k0=ab takes K0 once
from both halves' start poses by RELION's A-vs-B FSC; --k0=evenodd takes each half's own K0 from RELION's even/odd FSC at its
start.
--k-update=N then re-measures K every N accepted steps (0: K0 fixed), by --k-rule=evenodd (the half's own even/odd FSC) or gold
(A vs B between the halves; this needs --gpu-turns, so that the two halves take turns on the GPU, or --code=stream). --k-stop
converged|count as in pipelines.real_data. --restart-best (gold rule, --k-update > 0) lets each pass continue from its best state.

    python -m sfsc_refine.pipelines.simulated --init --dataset=SET                              (prints RUN=<the new run folder>)
    python -m sfsc_refine.pipelines.simulated --resume=RUN --dataset=SET --start=eman2|relion|identity|global|global_dk
                                       [--source=RUN] [--clusters=C] [--halves=A|B] [--cap=3000] [--n=N (tests)]
                                       [--code=gpu|stream|fast] [--prior=s_r_deg,s_t_vox,lam]
                                       [--shift-shells=half|N] [--freeze-shifts-after-pass=k]
                                       [--k0=ab|evenodd --relion-work=RUN [--k-update=N] [--k-rule=evenodd|gold] [--k-stop=...]
                                        [--gpu-turns] [--restart-best]]
Output: results/<date>/<run>/  (the layout of pipelines.simulated_eman2)

Was: five_cluster_from_start.py.
"""
import contextlib
import json
import shutil
import sys
import time

import numpy as np

from sfsc_refine import config
from sfsc_refine.fsc import wedge_average as fa                  # noqa: F401  (before the log tee: it reconfigures stdout on import)
from sfsc_refine.objective import shell_sfsc as oc
from sfsc_refine.pipelines import simulated_eman2 as fca

CAP = 3000
METHOD = {"eman2": "trans_e2rule", "relion": "trans_relstart",
          "identity": "trans_fast",
          "global": "trans_global", "global_dk": "trans_globaldk"}   # global: from pipelines.global_search


def start_poses(dataset, start, source, c, h, idx):
    """(R0, tau0 with the mean removed, record entries) of one half from the chosen iteration; start "identity": R0 = I, tau0 = 0
    (no source run); start "global" / "global_dk": the poses of pipelines.global_search stored in the source run."""
    from sfsc_refine.utils import paths as runs
    if start == "identity":
        return (np.tile(np.eye(3), (len(idx), 1, 1)), np.zeros((len(idx), 3)),
                dict(start_from="identity", start_iteration=None, start_run=None, start_choice="none (identity)", start_pick="identity"))
    if start in ("global", "global_dk"):                   # pipelines.global_search's poses in the source run folder;
        d = runs.RESULTS_HOME / source / f"c{c}" / h / start  # global_dk = its Dynamic K mode (folder global_dk)
        assert np.array_equal(np.load(d / "particle_index.npy"), idx), (source, c, h)
        return (np.load(d / "final_R.npy"), np.load(d / "final_tau.npy"),
                dict(start_from=start, start_iteration=None, start_run=source, start_choice="global_search.py" + ("" if start == "global" else " --mode=dk"),
                     start_pick=start))
    from sfsc_refine.relion import iterations as fit
    rn, x = fit.newest_choice(dataset, start, source, c)
    it = x["chosen_iteration"] if x["chosen_iteration"] is not None else (x["chosen_per_half"] or {}).get(h)
    assert it is not None, f"{rn}: no {start} start for {dataset} c{c} half {h}; not started (the student decides)"
    R, tau = fit.poses(start, runs.RESULTS_HOME / source, c, h, int(it), idx)
    m = tau.mean(0)
    return R, tau - m, dict(start_from=f"{start}:chosen", start_iteration=int(it), start_run=source, start_choice=rn,
                            start_pick="pair" if x["chosen_iteration"] is not None else "per half", start_window_A=x["range_A"],
                            start_rule=json.load(open(runs.RESULTS_HOME / rn / "iter_fsc.json"))["rule"],
                            start_shift_mean_removed_vox=[float(v) for v in m],
                            start_shift_median_vox=float(np.median(np.linalg.norm(tau - m, axis=1))))



STREAM = False   # set by --code=stream

def run_half(Ph, mask, R0, tau0, d, cap, code="gpu", fast_variant=None, prior=None, shift_ctl=None, k_update=None):
    from sfsc_refine.k_selection import cutoff as c1b
    from sfsc_refine.optimise import trans_align as ta
    K, f = c1b.k_of(ta.shift_volumes(Ph, np.einsum("nij,nj->ni", R0, tau0)), mask, R0)   # the K rule on the start map with its shifts
    assert code in ("fast", "gpu"), code
    shell_w = None
    if k_update is not None:                   # K0 (and weights) from RELION, kratchet
        assert code == "gpu", "the K options need --code=gpu"
        K = int(k_update.K)
        shell_w = None if k_update.w is None else np.asarray(k_update.w)
    if code in ("fast", "gpu"):       # objective.fast or objective.gpu, as pipelines.real_data.run_half
        from sfsc_refine.optimise import passes as tf
        sc_ = None if not shift_ctl else dict(shift_ctl, shells=(int(K) // 2 if shift_ctl.get("shells") == "half" else shift_ctl.get("shells")))  # as pipelines.real_data.run_half
        R, tau, info = tf.passes(Ph, mask, R0, tau0, str(d), int(K), cap=cap, max_passes=3, recenter=True, variant=fast_variant, prior=prior,
                                 shift_ctl=sc_, code=("stream" if (code == "gpu" and STREAM) else code), shell_w=shell_w, k_update=k_update)
        np.save(d / "final_tau.npy", tau)
        return R, dict(K=int(K), K_own_rule=int(c1b.k_of(ta.shift_volumes(Ph, np.einsum("nij,nj->ni", R0, tau0)), mask, R0)[0]) if k_update is not None else None,
                       fsc_start=[float(x) for x in f], cap=cap, accepted=int(sum(p["accepted"] for p in info)), passes=info,
                       evaluations=int(sum(p["evaluations"] for p in info)), sfsc_start=float(info[0]["J_start"]), sfsc_end=float(info[-1]["J_end"]),
                       hit_cap=bool(any(p["accepted"] >= cap for p in info)), variant="ours (C1 + C2) + shifts, re-centred; sfsc_fast " + str(fast_variant),
                       code=("trans_fast.passes (sfsc_stream.run, M56), from the chosen iteration's poses (five_cluster_from_start.py --code=stream)"
                             if (code == "gpu" and STREAM) else
                             "trans_fast.passes (sfsc_fast.run), from the chosen iteration's poses (five_cluster_from_start.py --code=fast)"))


def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    from sfsc_refine.utils import run_folder as B
    from sfsc_refine.utils import provenance as provenance
    from sfsc_refine.utils import paths as runs
    args = dict(a.lstrip("-").split("=", 1) for a in sys.argv[1:] if "=" in a)
    dataset = args["dataset"]
    provenance.require_clean_tree(False)
    prov_files = [config.package_file(__file__), "relion/iterations.py", "pipelines/simulated_eman2.py", "optimise/trans_align.py",
                  "objective/reference.py", "k_selection/cutoff.py"]
    if "--init" in sys.argv:
        out, _ = oc.run_folder("five-cluster-align")
        oc.write_provenance(str(out), prov_files,
                            dict(dataset=dataset, methods=list(METHOD.values()), cap_default=CAP, s164=True,
                                 halves="A = even index within the protein, B = odd; each aligned separately from the chosen iteration's poses"))
        print(f"RUN={out.name}", flush=True)
        return
    out, logs = runs.RESULTS_HOME / args["resume"], runs.LOGS_HOME / args["resume"]
    assert (out / "provenance.json").exists() and json.load(open(out / "provenance.json")).get("context", {}).get("s164"), \
        f"{out}: not a run made by five_cluster_from_start.py --init"
    logs.mkdir(parents=True, exist_ok=True)
    start, source = args["start"], args.get("source")
    assert start == "identity" or source, "--source=RUN is needed for --start=eman2|relion|global"
    assert start in METHOD, start
    method = METHOD[start]
    clusters = [int(x) for x in args.get("clusters", "0,1,2,3,4").split(",")]
    want = args.get("halves", "A,B").split(",")
    cap = int(args.get("cap", CAP))
    n_half = int(args["n"]) if "n" in args else None
    removed = sorted(({"soft"} & set(args)) | ({"fscw", "--fscw", "--fscw-relion"} & set(sys.argv[1:])))
    assert not removed, f"options not in this package (no soft poses, no FSC-weighted shells): {removed}"
    code = args.get("code", "gpu")                # gpu | stream | fast
    global STREAM
    if code == "stream":                         # --code=gpu with the streamed objective (same checks, same folder names)
        STREAM, code = True, "gpu"
    assert code in ("fast", "gpu"), code
    prior = None                                 # --prior=s_r_deg,s_t_vox,lam, method name + "_prior"
    if "prior" in args:
        a_, b_, c_ = (float(x) for x in args["prior"].split(","))
        assert code in ("fast", "gpu"), "--prior needs --code=fast|gpu"
        prior = dict(s_r_deg=a_, s_t_vox=b_, lam=c_)
        method = method + "_prior"
    shift_ctl = {}                               # as pipelines.real_data, method name + "_t1" / "_t3"
    if "shift-shells" in args:
        shift_ctl["shells"] = "half" if args["shift-shells"] == "half" else int(args["shift-shells"])
        method = method + "_t1"
    if "freeze-shifts-after-pass" in args:
        shift_ctl["freeze_after_pass"] = int(args["freeze-shifts-after-pass"])
        method = method + "_t3"
    shift_ctl = shift_ctl or None
    assert shift_ctl is None or code in ("fast", "gpu"), "shift switches need --code=fast|gpu"
    kr_args = None                               # K0 from RELION's A-vs-B FSC at both halves' starts
    if "k0" in args:                             # (--k0=ab), fixed (--k-update=0) or updated by RELION's even/odd FSC (--k-update=N --k-rule=evenodd)
        assert args["k0"] in ("ab", "evenodd") and code == "gpu" and "relion-work" in args, \
            "--k0=ab|evenodd needs --code=gpu and --relion-work=RUN (its c<k>/relion_average)"   # evenodd = each half's own K0 (RELION)
        kr_args = dict(every=int(args.get("k-update", 0)), rule=args.get("k-rule", "evenodd"), saturate=3, stop=args.get("k-stop", "converged"))
        assert kr_args["rule"] == "evenodd" or "--gpu-turns" in sys.argv[1:] or STREAM, \
            "A-vs-B updates on the simulated sets need --gpu-turns (M55) or --code=stream (M56: the streamed pair fits side by side)"
    if kr_args is not None:                      # method-name suffix from the K options
        if args["k0"] == "evenodd":              # each half's own K by RELION: fixed ("nmfix") or Dynamic K (separate)
            method = method + ("_nmfix" if kr_args["every"] == 0 else ("_nmcomb" if kr_args["rule"] == "gold" else "_nmsep"))
        elif kr_args["rule"] == "gold":          # Dynamic K (combined), from the A-vs-B K0
            assert kr_args["every"] > 0, "combined: dynamic"
            method = method + "_crab"
        else:
            method = method + ("_k0ab" if kr_args["every"] == 0 else "_creo")
    restart_best = "--restart-best" in sys.argv[1:]   # each pass continues from its best state
    if restart_best:
        assert kr_args is not None and kr_args["rule"] == "gold" and kr_args["every"] > 0, "--restart-best needs Dynamic K between halves"
        method = method + "_rb"
    if code == "gpu":                            # its own folder name, never the fast runs' folders
        method = method + "_gpu"
    fast_variant = None
    if code in ("fast", "gpu"):
        from sfsc_refine.pipelines import real_data as ra                 # before the output redirection (it reconfigures stdout on import)
        fast_variant = dict(ra.FAST_VARIANT)    # the switches validated for objective.fast
    with open(logs / f"five-cluster-from-start_{method}_c{'-'.join(map(str, clusters))}_{'-'.join(want)}.log", "a", encoding="utf-8") as lf:
        tee = B._Tee(lf, sys.__stdout__)
        with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
            for c in clusters:
                P, mask, ids = fca.load_cluster(c, dataset=dataset)
                for h, idx in fca.halves(len(P)).items():
                    if h not in want:
                        continue
                    sel = idx if n_half is None else idx[:n_half]
                    kr_ = None
                    key = f"c{c}/{h}/{method}"
                    d = out / f"c{c}" / h / method
                    if (d / "final_R.npy").exists():
                        print(f"[{key}] done before; skipped", flush=True)
                        continue
                    resumable = d.exists() and any((d / f).exists() for f in ("passes_ckpt.npz", "pass1"))
                    if d.exists() and not resumable:
                        shutil.rmtree(d)
                    d.mkdir(parents=True, exist_ok=True)
                    oc.write_arm_provenance(str(d), prov_files, dict(arm=key, dataset=dataset))   # this invocation's code
                    R0, tau0, sinfo = start_poses(dataset, start, source, c, h, idx)
                    R0, tau0 = R0[:len(sel)], tau0[:len(sel)]
                    print(f"[{key}] {len(sel)} particles, start {time.strftime('%H:%M')}" + ("; resuming from a checkpoint" if resumable else "")
                          + f"; from {start} iteration {sinfo['start_iteration']} ({sinfo['start_pick']}, {sinfo['start_choice']})", flush=True)
                    t0 = time.time()
                    if kr_args is not None:              # K0 once from both halves' start poses (A vs B by RELION), cached per protein
                        from sfsc_refine.k_selection import kratchet as krm
                        rw = runs.RESULTS_HOME / args["relion-work"] / f"c{c}" / "relion_average"
                        kr_ = krm.KRatchet(d / "kr", kr_args["rule"], kr_args["every"], kr_args["saturate"], P[sel], sel, rw, None, h,
                                           sync=(out / f"c{c}" / f"kr_sync_{method}") if kr_args["rule"] == "gold" else None,
                                           log=lambda m: print(m, flush=True), stop=kr_args["stop"])
                        if kr_args["rule"] == "gold":    # the pair takes turns on the GPU
                            kr_.turn = krm.GpuTurn(out / f"c{c}" / f"kr_sync_{method}" / "gpu.turn", log=lambda m: print(m, flush=True))
                        kr_.restart_best = restart_best
                        H2 = fca.halves(len(P))
                    if kr_args is not None and args["k0"] == "evenodd":   # this half's own K0 from RELION's even/odd FSC at its start
                        rule_ = kr_.rule                       # (also for the combined arm, whose updates are A vs B)
                        kr_.rule = "evenodd"
                        K0 = kr_.initial(R0, tau0)
                        kr_.rule = rule_
                        kr_.history[0]["k0_rule"] = "own half, RELION even/odd at the start"
                    elif kr_args is not None:
                        st_ = {}
                        for hh in "AB":
                            ii = H2[hh] if n_half is None else H2[hh][:n_half]
                            Rh_, th_, _ = (R0, tau0, None) if hh == h else start_poses(dataset, start, source, c, hh, H2[hh])
                            st_[hh] = dict(idx=ii, R=Rh_[:len(ii)], tau=th_[:len(ii)])
                        skey = f"{start}" + ("" if n_half is None else f"_n{n_half}")
                        K0, j0, f0, ex0 = krm.gold_k0(out / f"c{c}" / f"k0ab_{skey}.json", out / f"c{c}" / f"k0ab_work_{skey}", lambda i: P[i],
                                                       st_["A"], st_["B"], rw, None, P.shape[-1], log=lambda m: print(m, flush=True))
                        kr_.set_initial(K0, j0, f0, ex0)
                    R, info = run_half(P[sel], mask, R0, tau0, d, cap, code, fast_variant, prior, shift_ctl, k_update=kr_)
                    if kr_ is not None:
                        info.update(**({} if not getattr(kr_, "restart_best", False) else dict(restart_best=True, restarts=kr_.restarts)))
                        info.update(k_ratchet=dict(kr_args, **kr_.state()), K_end=int(kr_.K), K_rule=("K0: this half's own, RELION's even/odd FSC at its start; " if args["k0"] == "evenodd" else "K0: RELION's A-vs-B FSC at both starts; ")
                                    + ("fixed" if kr_args["every"] == 0 else f"then RELION's even/odd FSC every {kr_args['every']} accepted steps and at each stop (converged-K rule)"),
                                    fscw_relion=False)
                        kr_.finish(R, np.load(d / "final_tau.npy"))   # the final poses for the other half's remaining checks
                                                                      # (gold), as pipelines.real_data
                    info["prior"] = None if prior is None else dict(prior)
                    info["shift_ctl"] = None if shift_ctl is None else dict(shift_ctl)
                    info["soft"] = None
                    info.update(sinfo)
                    np.save(d / "final_R.npy", np.asarray(R))
                    np.save(d / "particle_index.npy", sel)
                    np.save(d / "start_R.npy", R0)
                    np.save(d / "start_tau.npy", tau0)
                    r = dict(cluster=c, half=h, method=method, dataset=dataset, n=len(sel), particle_index_within_cluster=sel.tolist(),
                             ids=[ids[i] for i in sel], wall_minutes=(time.time() - t0) / 60, shared_machine=True, **info)
                    oc.dump(d / "record.json", r)
                    fca.collect(out)
                    print(f"[{key}] done in {r['wall_minutes']:.1f} min: K {info['K']}, accepted {info['accepted']}, passes {len(info['passes'])}"
                          + (", HIT THE CAP" if info["hit_cap"] else ""), flush=True)
                    import cupy as cp
                    cp.get_default_memory_pool().free_all_blocks()
    print(f"output -> {out}")


if __name__ == "__main__":
    main()
