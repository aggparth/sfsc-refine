#!/usr/bin/env python3
"""SFSC refiner (the SFSC objective plus shifts) on the simulated sets, from EMAN2's, RELION's or the global search's poses.

Each half of each simulated protein is started from EMAN2's or RELION's poses of the iteration chosen by relion.iterations
(newest_choice), from the poses of pipelines.global_search, or from identity (direct). It is the counterpart of
pipelines.real_data --start=eman2:N / relion:N for the five simulated proteins.

Per protein c and half h (A = even, B = odd index within the protein):
  start   --start=eman2|relion: the newest start-choice run (relion.iterations) for this set, program and source run whose check
          passed for the protein and which scored all iterations: its pair pick, else this half's own pick; the poses of that
          iteration converted as there (EMAN2: R as its final_R.npy, shifts with the axes reversed, signs +, as is; RELION: as
          relion.baseline imports run_data.star); the mean shift removed (a common shift only moves the map).
          --start=global-search: the final poses of pipelines.global_search with Dynamic K in the source run (<RUN>/c<c>/<half>/
          gs2_dk, its default tag: the search stopped at its hand-over point, 7.5 deg by default; --handover=15|3.75 there stops
          after the 15 deg rounds or runs the whole search), method name sfsc_gs2_dk (= --start=stored:gs2_dk). Until 12 Dec 2026
          global-search read the research code's search, folder global_dk; --start=global_dk and --start=global still read those
          folders. --start=stored:<arm>: the final poses of any arm stored in the source run (<RUN>/c<c>/<half>/<arm>, e.g. the
          global search's hand-over arms gs2_dk_after15), method name sfsc_<arm>. --start=direct: R0 = I, tau0 = 0, no source
          run. Old spelling still works, with a note: --start=identity (now direct)
  K       Dynamic K between the halves (k_selection.kratchet): the starting K once from both halves' start poses by RELION's
          FSC of half A against half B (kratchet.gold_k0, cached per protein; --starting-k=between-halves, the only choice), then
          measured again every --dynamic-k-every accepted steps (5) and wherever the optimiser stops; K only rises (old spellings
          --k0=ab, --k-update still work, with a note). --relion-work=RUN names the run whose c<k>/relion_average
          holds RELION's inputs. The two halves exchange poses through a sync folder, so half A and half B run as two
          processes at the same time; they take turns on the GPU when the plan says so (or with --gpu-turns, or a forced
          --code). A half waiting for the other stops when the other has stopped or has written no heartbeat for 15
          minutes (k_selection.pair; setting partner_timeout_min).
  run     optimise.passes.passes from (R0, tau0): translation on, re-centred between passes, at most 3 passes, the accepted-step
          ceiling --cap (3000) per pass; checkpointed, so a stopped half resumes. The objective, batches and GPU turns are the
          planner's (--code=auto, the default since 11 Dec 2026, sfsc_refine.plan.choose: one plan per pair, a resumed half
          keeps its checkpoint's objective) or forced (--code=gpu --gpu-turns: objective.gpu; --code=stream: objective.stream,
          the same numbers to rounding; both with the batches and turns used before 11 Dec 2026), with the real_data.FAST_VARIANT
          switches (gradient from the rotated particle, step rule grow, stop_rel 1e-6; no crop)
  saved   <run>/c<c>/<h>/<method>/final_R.npy, final_tau.npy (shifts relative to the original particles), start_R.npy,
          start_tau.npy, particle_index.npy, record.json (with the start's run, iteration and rule), provenance.json (the code of
          the invocation that ran the half; provenance_resume<k>.json for each later invocation that resumed it from its
          checkpoint); align.json rebuilt (simulated_eman2.collect)
  methods METHOD maps --start to the folder name (eman2 -> sfsc_e2rule, relion -> sfsc_relstart, direct -> sfsc_fast,
          global -> sfsc_global, global_dk -> sfsc_globaldk; global-search and stored:<arm> -> sfsc_<arm>, e.g. sfsc_gs2_dk),
          then _crab (Dynamic K between halves), _rb (restarts: the default since 12 Dec 2026; --no-restart-best: none, the
          folder of before) and _gpu. Until 10 Dec 2026 the folders began with trans_ instead of sfsc_: a protein of the run that
          already has the trans_ folder keeps using it (a finished half is skipped, an unfinished one resumes).
Nothing here uses the true poses.

    python -m sfsc_refine.pipelines.simulated --init --dataset=SET                              (prints RUN=<the new run folder>)
    python -m sfsc_refine.pipelines.simulated --resume=RUN --dataset=SET --start=eman2|relion|direct|global-search|global
                                       [--source=RUN] [--clusters=C] [--halves=A|B] [--cap=3000] [--n=N (tests)]
                                       --relion-work=RUN [--dynamic-k-every=5] [--code=auto|gpu|stream] [--gpu-turns]
                                       [--no-restart-best]
Output: results/<date>/<run>/  (the layout of pipelines.simulated_eman2)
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
from sfsc_refine import naming
from sfsc_refine.utils.errors import UserError, program

CAP = 3000
METHOD = {"eman2": "sfsc_e2rule", "relion": "sfsc_relstart",          # keyed by the internal start names, which are recorded
          "identity": "sfsc_fast",                                     # (start_from) and name the starting-K cache (k0ab_<start>)
          "global": "sfsc_global", "global_dk": "sfsc_globaldk"}   # global: from pipelines.global_search
START = {"direct": "identity", "global-search": "stored:gs2_dk"}   # --start value -> internal start name (the others are the same);
# global-search read global_dk until 12 Dec 2026


def arm_folder(out, c, method):
    """The arm folder's name for protein c: `method` (sfsc_...), or its name until 10 Dec 2026 (trans_...) when run `out`
    already has that folder for the protein in either half and no sfsc_ one, so both halves use the same name (their sync
    folder is named after it)."""
    old = "trans_" + method[len("sfsc_"):]
    have = lambda f: any(naming.arm_dir(out, f"c{c}", h, f).exists() for h in ("A", "B"))
    return old if have(old) and not have(method) else method


def start_poses(dataset, start, source, c, h, idx):
    """(R0, tau0 with the mean removed, record entries) of one half from the chosen iteration; start "identity": R0 = I, tau0 = 0
    (no source run); start "global" / "global_dk": the poses of pipelines.global_search stored in the source run."""
    from sfsc_refine.utils import paths as runs
    if start == "identity":
        return (np.tile(np.eye(3), (len(idx), 1, 1)), np.zeros((len(idx), 3)),
                dict(start_from="identity", start_iteration=None, start_run=None, start_choice="none (identity)", start_pick="identity"))
    if start in ("global", "global_dk"):                   # pipelines.global_search's poses in the source run folder;
        d = naming.find_arm(runs.RESULTS_HOME / source, f"c{c}", h, start)  # global_dk = its Dynamic K mode (folder global_dk)
        if not np.array_equal(np.load(d / "particle_index.npy"), idx):
            raise UserError(f"{source} c{c} half {h}: {start}'s particles are not this half's (another split)")
        return (np.load(d / "final_R.npy"), np.load(d / "final_tau.npy"),
                dict(start_from=start, start_iteration=None, start_run=source, start_choice="global_search.py" + ("" if start == "global" else " --mode=dk"),
                     start_pick=start))
    if start.startswith("stored:"):                        # any stored arm of the source run (e.g. the global search's hand-over
        arm = start.split(":", 1)[1]                       # arms), read as the global arms above (shifts as stored)
        d = naming.find_arm(runs.RESULTS_HOME / source, f"c{c}", h, arm)
        if not np.array_equal(np.load(d / "particle_index.npy"), idx):
            raise UserError(f"{source} c{c} half {h}: {arm}'s particles are not this half's (another split)")
        return (np.load(d / "final_R.npy"), np.load(d / "final_tau.npy"),
                dict(start_from=start, start_iteration=None, start_run=source, start_choice=f"stored arm {arm}", start_pick=arm))
    from sfsc_refine.relion import iterations as fit
    rn, x = fit.newest_choice(dataset, start, source, c)
    it = x["chosen_iteration"] if x["chosen_iteration"] is not None else (x["chosen_per_half"] or {}).get(h)
    if it is None:
        raise UserError(f"{rn}: no {start} start for {dataset} c{c} half {h}; not started (the student decides)")
    R, tau = fit.poses(start, runs.RESULTS_HOME / source, c, h, int(it), idx)
    m = tau.mean(0)
    return R, tau - m, dict(start_from=f"{start}:chosen", start_iteration=int(it), start_run=source, start_choice=rn,
                            start_pick="pair" if x["chosen_iteration"] is not None else "per half", start_window_A=x["range_A"],
                            start_rule=json.load(open(runs.RESULTS_HOME / rn / "iter_fsc.json"))["rule"],
                            start_shift_mean_removed_vox=[float(v) for v in m],
                            start_shift_median_vox=float(np.median(np.linalg.norm(tau - m, axis=1))))




def run_half(Ph, mask, R0, tau0, d, cap, fast_variant, k_update, choice=None):
    """One half: optimise.passes.passes from (R0, tau0) on the GPU with the objective and batches of `choice` (plan.RunChoice;
    None: objective.gpu with the default batches), K from k_update (Dynamic K between halves); as pipelines.real_data.run_half."""
    from sfsc_refine import plan as pl
    from sfsc_refine.objective.settings import RunSettings
    from sfsc_refine.optimise import passes as tf
    choice = pl.RunChoice("gpu", True, source="default") if choice is None else choice
    code = choice.code
    K = int(k_update.K)
    R, tau, info = tf.passes(Ph, mask, R0, tau0, str(d), K, cap=cap, max_passes=3, recenter=True, variant=fast_variant,
                             code=code, k_update=k_update, settings=RunSettings(**choice.settings()))
    np.save(d / "final_tau.npy", tau)
    return R, dict(K=K, cap=cap, accepted=int(sum(p["accepted"] for p in info)), passes=info,
                   evaluations=int(sum(p["evaluations"] for p in info)), sfsc_start=float(info[0]["J_start"]), sfsc_end=float(info[-1]["J_end"]),
                   hit_cap=bool(any(p["accepted"] >= cap for p in info)), variant_switches=fast_variant,
                   code=f"optimise.passes.passes (objective.{code}.run), from the start's poses (pipelines.simulated; "
                        f"{choice.text()})", run_choice=dict(code=code, turns=choice.turns, gbatch=choice.gbatch,
                                                              sbatch=choice.sbatch, cache_gb=choice.cache_gb, source=choice.source))


def _options():
    from sfsc_refine.utils.cli import Options
    gone = "not in this package (removed: soft poses, FSC-weighted shells, the pose prior, the shift switches, the count stop)"
    return Options(values=("dataset", "resume", "start", "source", "clusters", "halves", "cap", "n", "code", "starting-k",
                           "k-rule", "k-stop", "dynamic-k-every", "relion-work"),
                   renamed={"start": ("start", {"identity": "direct"}),
                            "k0": ("starting-k", {"ab": "between-halves"}), "k-update": ("dynamic-k-every", None)},
                   flags=("init", "gpu-turns", "restart-best", "no-restart-best"),
                   removed={k: gone for k in ("soft", "prior", "shift-shells", "freeze-shifts-after-pass", "k-saturate", "fscw",
                                              "fscw-relion")},
                   prog="sfsc-simulated")


OPTIONS = _options()


@program
def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    from sfsc_refine.utils import run_folder as B
    from sfsc_refine.utils import provenance as provenance
    from sfsc_refine.utils import paths as runs
    args = OPTIONS.parse(sys.argv[1:])        # stops on an unknown, removed or malformed option
    dataset = args["dataset"]
    provenance.require_clean_tree(False)
    prov_files = [config.package_file(__file__), "relion/iterations.py", "pipelines/simulated_eman2.py", "optimise/trans_align.py",
                  "optimise/passes.py", "objective/core.py", "objective/gpu.py", "objective/stream.py", "objective/settings.py",
                  "k_selection/kratchet.py"]
    if "--init" in sys.argv:
        out, _ = oc.run_folder("five-cluster-align")
        oc.write_provenance(str(out), prov_files,
                            dict(dataset=dataset, methods=list(METHOD.values()), cap_default=CAP, simulated_run=True,
                                 halves="A = even index within the protein, B = odd; each aligned separately from the chosen iteration's poses"))
        print(f"RUN={out.name}", flush=True)
        return
    out, logs = runs.RESULTS_HOME / args["resume"], runs.LOGS_HOME / args["resume"]
    ctx = json.load(open(out / "provenance.json")).get("context", {}) if (out / "provenance.json").exists() else {}
    if not (ctx.get("simulated_run") or ctx.get("s164")):      # s164: the same mark in runs made before 10 Dec
        raise SystemExit(f"{out}: not a run made by sfsc-simulated --init")
    logs.mkdir(parents=True, exist_ok=True)
    start, source = START.get(args["start"], args["start"]), args.get("source")
    if not (start == "identity" or source):
        raise UserError("--source=RUN is needed for --start=eman2|relion|global-search|global")
    if start not in METHOD and not (start.startswith("stored:") and len(start) > 7):
        raise UserError(f"--start={args['start']}: one of eman2, relion, direct, global-search, global, global_dk, stored:<arm>")
    method = METHOD[start] if start in METHOD else "sfsc_" + start.split(":", 1)[1]
    clusters = [int(x) for x in args.get("clusters", "0,1,2,3,4").split(",")]
    want = args.get("halves", "A,B").split(",")
    cap = int(args.get("cap", CAP))
    n_half = int(args["n"]) if "n" in args else None
    code = args.get("code", "auto")               # auto (the planner) | gpu | stream (forced; the same folder names)
    from sfsc_refine import plan as pl
    if code not in pl.CODES:
        raise UserError(f"--code={code}: auto, gpu or stream (the CPU path was removed)")
    if "relion-work" not in args:
        raise UserError("--relion-work=RUN is needed (its c<k>/relion_average holds RELION's inputs for Dynamic K)")
    if not (args.get("starting-k", "between-halves") == "between-halves" and args.get("k-rule", "gold") == "gold"
            and args.get("k-stop", "converged") == "converged"):
        raise UserError("K: starting K and Dynamic K between halves, stopped when converged (the other K options were removed)")
    kr_args = dict(every=int(args.get("dynamic-k-every", 5)), rule="gold", stop="converged")   # rule, stop: recorded (the only
    if kr_args["every"] <= 0:                                                                   # ones)
        raise UserError("--dynamic-k-every must be > 0 (Dynamic K)")
    if code == "gpu" and "--gpu-turns" not in sys.argv[1:]:   # forced: the behaviour before 11 Dec 2026 (always turns)
        raise UserError("with --code=gpu the halves of a simulated set take turns on the GPU: give --gpu-turns (or --code=auto)")
    forced_turns = True if (code != "auto" or "--gpu-turns" in sys.argv[1:]) else None
    method = method + "_crab"                    # Dynamic K between halves, from the starting K between halves
    from sfsc_refine.pipelines.real_data import restarts_of
    restart_best = restarts_of(sys.argv[1:], kr_args["every"])   # each pass continues from its best state (the default)
    if restart_best:
        method = method + "_rb"
    method = method + "_gpu"
    from sfsc_refine.pipelines import real_data as ra                     # before the output redirection (it reconfigures stdout on import)
    fast_variant = dict(ra.FAST_VARIANT)
    from sfsc_refine.utils import progress                     # progress.log, progress/<arm>.json, README.md and figures
    with open(logs / f"five-cluster-from-start_{method}_c{'-'.join(map(str, clusters))}_{'-'.join(want)}.log", "a", encoding="utf-8") as lf, \
            progress.Tracker(logs, run_dir=out, cap=cap, stop_rel=fast_variant["stop_rel"]) as prog:
        tee = B._Tee(lf, sys.__stdout__, prog)
        with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
            new_method = method
            for c in clusters:
                method = arm_folder(out, c, new_method)
                P, mask, ids = fca.load_cluster(c, dataset=dataset)
                for h, idx in fca.halves(len(P)).items():
                    if h not in want:
                        continue
                    sel = idx if n_half is None else idx[:n_half]
                    key = f"c{c}/{h}/{method}"
                    d = naming.arm_dir(out, f"c{c}", h, method)
                    if (d / "final_R.npy").exists():
                        print(f"[{key}] done before; skipped", flush=True)
                        continue
                    resumable = d.exists() and any((d / f).exists() for f in ("passes_ckpt.npz", "pass1"))
                    if d.exists() and not resumable:
                        shutil.rmtree(d)
                    d.mkdir(parents=True, exist_ok=True)
                    naming.write_arm_config(d, "sfsc-simulated", dataset, f"c{c}", h, method)    # what this arm is
                    oc.write_arm_provenance(str(d), prov_files, dict(arm=key, dataset=dataset))   # this invocation's code
                    from sfsc_refine.k_selection import pair as kp  # the pair's sync folder: plan, GPU turn, starting K, heartbeat
                    pair = kp.HalfPair(out / f"c{c}" / f"kr_sync_{method}", h, log=lambda m: print(m, flush=True),
                                       log_file=lf.name).start()
                    from sfsc_refine.optimise import passes as tp   # the objective, batches and turns (plan.choose), in
                    n_max = max(len(ii if n_half is None else ii[:n_half]) for ii in fca.halves(len(P)).values())   # plan.json;
                    problem = pl.Problem(n_max, P.shape[-1])                                   # the pair's plan in its sync folder
                    choice = pl.choose(code, problem, turns=forced_turns, pair_file=pair.plan_file,
                                       checkpoint_code=tp.code_of_checkpoint(d), by=f"c{c} half {h}", log=lambda m: print(m, flush=True))
                    pl.record(d, problem, choice, log=lambda m: print(m, flush=True))
                    R0, tau0, sinfo = start_poses(dataset, start, source, c, h, idx)
                    R0, tau0 = R0[:len(sel)], tau0[:len(sel)]
                    print(f"[{key}] {len(sel)} particles, start {time.strftime('%H:%M')}" + ("; resuming from a checkpoint" if resumable else "")
                          + f"; from {start} iteration {sinfo['start_iteration']} ({sinfo['start_pick']}, {sinfo['start_choice']})", flush=True)
                    t0 = time.time()
                    from sfsc_refine.k_selection import kratchet as krm   # K0 once from both halves' start poses (A vs B by
                    rw = runs.RESULTS_HOME / args["relion-work"] / f"c{c}" / "relion_average"   # RELION), cached per protein
                    kr_ = krm.KRatchet(d / "kr", kr_args["every"], sel, rw, None, h, pair.sync, P.shape[-1],
                                       log=lambda m: print(m, flush=True))
                    kr_.pair = pair                         # a wait at a check stops when the other half has stopped
                    if choice.turns:                        # the two halves take turns on the GPU
                        kr_.turn = pair.gpu_turn()
                    kr_.restart_best = restart_best
                    H2 = fca.halves(len(P))
                    st_ = {}
                    for hh in "AB":
                        ii = H2[hh] if n_half is None else H2[hh][:n_half]
                        Rh_, th_, _ = (R0, tau0, None) if hh == h else start_poses(dataset, start, source, c, hh, H2[hh])
                        st_[hh] = dict(idx=ii, R=Rh_[:len(ii)], tau=th_[:len(ii)])
                    skey = start.replace(":", "-") + ("" if n_half is None else f"_n{n_half}")   # no ":" in file names (stored:<arm>)
                    K0, j0, f0, ex0 = pair.starting_k(out / f"c{c}" / f"k0ab_{skey}.json", out / f"c{c}" / f"k0ab_work_{skey}",
                                                      st_["A"], st_["B"], rw, None, P.shape[-1])
                    kr_.set_initial(K0, j0, f0, ex0)
                    R, info = run_half(P[sel], mask, R0, tau0, d, cap, fast_variant, kr_, choice=choice)
                    info.update(**({} if not restart_best else dict(restart_best=True, restarts=kr_.restarts)))
                    info.update(k_ratchet=dict(kr_args, **kr_.state()), K_end=int(kr_.K),
                                K_rule=f"Dynamic K: K0 from RELION's FSC between the halves at both starts, then every {kr_args['every']} "
                                       "accepted steps and at every stop of the optimiser; K only rises")
                    kr_.finish(R, np.load(d / "final_tau.npy"))   # the final poses for the other half's remaining checks
                    pair.close("done")                            # the other half no longer waits for this one's heartbeat
                    info.update(sinfo)
                    np.save(d / "final_R.npy", np.asarray(R))
                    np.save(d / "particle_index.npy", sel)
                    np.save(d / "start_R.npy", R0)
                    np.save(d / "start_tau.npy", tau0)
                    r = dict(cluster=c, half=h, method=method, dataset=dataset, n=len(sel), particle_index_within_cluster=sel.tolist(),
                             ids=[ids[i] for i in sel], wall_minutes=(time.time() - t0) / 60, shared_machine=True, **info)
                    oc.dump(d / "record.json", r)
                    fca.collect(out)
                    print(f"[{key}] done in {r['wall_minutes']:.1f} min: K {info['K_end']} (from K0 {info['K']}), accepted {info['accepted']}, passes {len(info['passes'])}"
                          + (", HIT THE CAP" if info["hit_cap"] else ""), flush=True)
                    import cupy as cp
                    cp.get_default_memory_pool().free_all_blocks()
    print(f"output -> {out}")


if __name__ == "__main__":
    main()
