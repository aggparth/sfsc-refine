#!/usr/bin/env python3
"""EMAN2 alignment of the simulated clusters, per half, with the stop rule and resume logic shared by the EMAN2 runners.

For each simulated cluster (500 particles: groups 0-4 x 100, in that order; each cluster is a different protein), the particles
are split by their index within the cluster: half A = even indices, half B = odd (250 each). EMAN2 (e2spt_align + e2spt_average)
aligns each half separately from identity; nothing is shared between the halves (the gold-standard protocol, Scheres & Chen 2012).
The method on these sets is EMAN2 only (METHODS); the SFSC alignment of the same sets is pipelines.simulated.

Contents:
  load_cluster       all particles of a cluster (groups 0-4 in order), the shared mask, (group, file id) per particle
  halves             {A: even positions, B: odd positions}
  run_eman2          the EMAN2 loop on one half: e2spt_align + e2spt_average for at most `iters` iterations, with poses, reference
                     and a trajectory entry saved after each iteration so that a stopped run resumes after its last complete
                     iteration. With `settle` it stops when the median per-particle pose change from the previous iteration (the
                     common rotation removed: eman2.settle.deviations) is below `settle` deg in `run` iterations in a row
                     (settled, last_changes); without it a fixed number of iterations runs. A ceiling reached without settling
                     is flagged in the stop reason
  collect            align.json rebuilt from every half's record.json (several processes can work in one run folder)
  main               the command line below

Options of main():
  --dataset=10deg|cone10   which simulated set (io.datasets; default 10deg). cone10 = the 10-degree cone set at SNR 0.1,
                           5 proteins x 5 groups of 100, the same layout.
  --clusters=0,1,2,3,4     the clusters to align
  --halves=A,B             a subset of the halves (one process of several)
  --eman2-iters=N          the number of iterations, or the ceiling with --eman2-settle (default 5)
  --eman2-settle=DEG       stop when the median pose change is below DEG (see run_eman2)
  --eman2-settle-run=K     the change must be below DEG in K iterations in a row (default 1)
  --threads=N              EMAN2 threads (default 16; at most one per particle)
  --init                   create the run folder and its provenance, print RUN=<name>, stop; the workers then use --resume.
                           Each half writes <cell>/record.json and align.json is rebuilt from all of them, so several
                           processes can work in one run folder (each with its own log file).
  --resume=RUN             continue in an existing run folder (a name, or an absolute path for scratch runs)

Saved per half: final_R.npy (the package's pose convention), EMAN2's own files, and an entry in align.json (settings, wall time).
Nothing here uses the true poses; every score is computed afterwards from the saved poses. A cell whose final_R.npy exists is
skipped, so a run can be resumed. Wall times are measured on a shared machine.

    python -m sfsc_refine.pipelines.simulated_eman2 --methods=eman2 [--clusters=0,1,2,3,4] [--threads=16]
    smoke tests: --scratch=DIR [--n=20] [--eman2-iters=1]
Output: results/<date>/<run>/   c<cluster>/<half>/eman2/ ; align.json ; align.md
"""
import contextlib
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

from sfsc_refine import config
from sfsc_refine.fsc import wedge_average as fa                  # noqa: F401  (before the log tee: it reconfigures stdout on import)
from sfsc_refine.objective import shell_sfsc as oc
from sfsc_refine import naming
from sfsc_refine.utils.errors import UserError, program

METHODS = ("eman2",)          # the SFSC alignment of these sets is pipelines.simulated
CAP = 300
EMAN2_ITERS = 5


def load_cluster(c, per_group=100, dataset="10deg"):
    """All particles of a cluster, groups 0-4 in order; the shared mask; (group, file id) per particle."""
    from sfsc_refine.io import datasets as dataset_specs
    from sfsc_refine.io.mrc import READ_mrc
    spec = dataset_specs.get(dataset)
    P, ids = [], []
    for g in range(5):
        parts, _, gid = spec.load(c, g, per_group)
        P += parts
        ids += [(g, int(i)) for i in gid]
    return np.array(P), READ_mrc(spec.mask_path), ids


def halves(n):
    return dict(A=np.arange(0, n, 2), B=np.arange(1, n, 2))


def settled(traj, settle, run):
    """The stop test: the median pose change was below `settle` deg in each of the last `run` iterations (None: never stops)."""
    ch = [t.get("median_change_deg") for t in traj[-run:]]
    return settle is not None and len(ch) == run and all(c is not None and c < settle for c in ch)


def last_changes(traj, run):
    return ", ".join(f"{t['median_change_deg']:.3f}" for t in traj[-run:])


def run_eman2(Ph, d, threads, iters, log, settle=None, run=1):
    from sfsc_refine.eman2 import commands as eb
    config.require("eman2_bin")
    from sfsc_refine.io.mrc import WRITE_mrc
    (d / "to_hdf.py").write_text(eb.TO_HDF)
    (d / "read_parms.py").write_text(eb.READ_PARMS)
    if not (d / "ref_00.hdf").exists():          # the conversion writes stack.hdf, then ref_00.hdf last
        for i, p in enumerate(Ph):
            WRITE_mrc(str(d / f"p{i:03d}.mrc"), np.asarray(p, dtype=np.float32))
        eb.eman([str(d / "to_hdf.py"), str(d)], d, log)
    for f in d.glob("p*.mrc"):
        f.unlink()
    from sfsc_refine.eman2.settle import deviations
    th = str(min(int(threads), len(Ph)))          # more threads than particles crashes e2spt_align (box check)
    traj, Rprev, stop = [], None, f"{iters} iterations"
    # resume: iterations whose poses, reference and trajectory entry are all saved
    done = 0
    while all((d / f).exists() for f in (f"poses_{done + 1:02d}.npy", f"ref_{done + 1:02d}.hdf", f"traj_{done + 1:02d}.json")):
        done += 1
        traj.append(json.load(open(d / f"traj_{done:02d}.json")))
    if done:
        Rprev = R = np.load(d / f"poses_{done:02d}.npy")
        print(f"    EMAN2: resumed after iteration {done}", flush=True)
        if settled(traj, settle, run):
            return R, dict(iterations=len(traj), threads=int(th), trajectory=traj, settle_deg=settle, settle_run=run, max_iterations=iters,
                           stop_reason=f"median pose change < {settle} deg in {run} iteration(s) in a row "
                                       f"({last_changes(traj, run)})", resumed_after=done)
    for it in range(done + 1, iters + 1):
        eb.eman([os.path.join(eb.EMAN, "e2spt_align.py"), str(d / "stack.hdf"), str(d / f"ref_{it - 1:02d}.hdf"), "--path", str(d),
                 "--iter", str(it), "--threads", th], d, log)
        eb.eman([os.path.join(eb.EMAN, "e2spt_average.py"), "--path", str(d), "--iter", str(it), "--threads", th], d, log)
        shutil.copyfile(d / f"threed_{it:02d}.hdf", d / f"ref_{it:02d}.hdf")
        eb.eman([str(d / "read_parms.py"), str(d / f"particle_parms_{it:02d}.json"), str(d / f"xf_{it:02d}.json")], d, log)
        R, t = eb.poses_from(d / f"xf_{it:02d}.json", len(Ph))
        np.save(d / f"poses_{it:02d}.npy", R)
        ch = float(np.median(deviations(Rprev, R))) if Rprev is not None else None
        traj.append(dict(iter=it, translation_median_vox=float(np.median(np.linalg.norm(t, axis=1))),
                         translation_max_vox=float(np.linalg.norm(t, axis=1).max()), median_change_deg=ch))
        oc.dump(d / f"traj_{it:02d}.json", traj[-1])        # written last: the iteration is complete
        print(f"    EMAN2 iteration {it}: translation median {traj[-1]['translation_median_vox']:.2f} vox"
              + (f"; median pose change {ch:.3f} deg" if ch is not None else ""), flush=True)
        Rprev = R
        if settled(traj, settle, run):
            stop = (f"median pose change {ch:.3f} < {settle} deg" if run == 1 else
                    f"median pose change < {settle} deg in {run} iterations in a row ({last_changes(traj, run)})")
            break
    if settle is not None and stop.endswith("iterations"):
        stop = f"ceiling: {iters} iterations without settling (flagged)"
    return R, dict(iterations=len(traj), threads=int(th), trajectory=traj, settle_deg=settle, settle_run=run, max_iterations=iters, stop_reason=stop)


def collect(out):
    """align.json rebuilt from every half's record.json (several processes may work in one run folder)."""
    rec = {}
    old = out / "align.json"
    if old.exists():                                   # records kept only here by earlier runs
        rec.update(json.load(open(old)))
    for f in naming.arm_files(out, "record.json", legacy_glob="c*/*/*/record.json"):
        r = json.load(open(f))
        rec[f"c{r['cluster']}/{r['half']}/{r['method']}"] = r
    tmp = out / f"align.json.tmp{os.getpid()}"              # one per process: two may rebuild at once
    oc.dump(tmp, rec)
    os.replace(tmp, out / "align.json")
    return rec


from sfsc_refine.utils.cli import Options                       # noqa: E402

# every option main reads (tests/cpu/test_cli.py checks this); anything else stops the program
OPTIONS = Options(values=("scratch", "methods", "clusters", "dataset", "halves", "n", "cap", "threads", "eman2-iters",
                          "eman2-settle", "eman2-settle-run", "resume"),
                  flags=("init", "allow-dirty"),
                  prog="sfsc-eman2-simulated")


@program
def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    OPTIONS.check()                           # stops on an unknown or malformed option
    from sfsc_refine.utils import run_folder as B
    from sfsc_refine.utils import provenance as provenance
    from sfsc_refine.utils import paths as runs
    args = dict(a.lstrip("-").split("=", 1) for a in sys.argv[1:] if "=" in a)
    scratch = args.get("scratch")
    methods = args.get("methods", ",".join(METHODS)).split(",")
    if not all(m in METHODS for m in methods):
        raise UserError(f"--methods={','.join(methods)}: known methods {', '.join(METHODS)}")
    clusters = [int(x) for x in args.get("clusters", "0,1,2,3,4").split(",")]
    dataset = args.get("dataset", "10deg")
    want_halves = args.get("halves", "A,B").split(",")
    n_half = int(args["n"]) if "n" in args else None
    cap = int(args.get("cap", CAP))
    threads = args.get("threads", "16")
    eman_iters = int(args.get("eman2-iters", EMAN2_ITERS))
    settle = float(args["eman2-settle"]) if "eman2-settle" in args else None
    settle_run = int(args.get("eman2-settle-run", 1))
    provenance.require_clean_tree("--allow-dirty" in sys.argv or scratch is not None)
    if "resume" in args:
        if os.path.isabs(args["resume"]):            # a folder given by path (scratch runs)
            out = logs = __import__("pathlib").Path(args["resume"])
        else:
            out, logs = runs.RESULTS_HOME / args["resume"], runs.LOGS_HOME / args["resume"]
        logs.mkdir(parents=True, exist_ok=True)
    else:
        out, logs = oc.run_folder("five-cluster-align", scratch=scratch)
        if scratch is None:
            oc.write_provenance(str(out), [config.package_file(__file__), "eman2/commands.py"],
                                dict(methods=methods, clusters=clusters, dataset=dataset, n_half=n_half, cap=cap, threads=threads,
                                     eman2_iters=eman_iters, eman2_settle_deg=settle, eman2_settle_run=settle_run,
                                     halves="A = even index within the cluster, B = odd; each aligned separately from identity"))
    if "--init" in sys.argv:
        print(f"RUN={out.name}", flush=True)
        return
    rec = collect(out)
    tag = "" if "resume" not in args else f"_{'-'.join(methods)}_c{'-'.join(map(str, clusters))}_{'-'.join(want_halves)}"
    with open(logs / f"five-cluster-align{tag}.log", "a", encoding="utf-8") as lf:
        tee = B._Tee(lf, sys.__stdout__)
        with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
            if "eman2" in methods:
                from sfsc_refine.eman2 import commands as eb
                config.require("eman2_bin")
                ver = subprocess.run([os.path.join(eb.EMAN, "python"), os.path.join(eb.EMAN, "e2version.py")], capture_output=True, text=True,
                                     env={k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}).stdout.strip().splitlines()[:2]
                rec.setdefault("_eman2_version", ver)
                print(f"EMAN2: {ver}", flush=True)
            for c in clusters:
                P, mask, ids = load_cluster(c, dataset=dataset)
                for h, idx in halves(len(P)).items():
                    if h not in want_halves:
                        continue
                    sel = idx if n_half is None else idx[:n_half]
                    Ph = P[sel]
                    for m in methods:
                        key = f"c{c}/{h}/{m}"
                        d = naming.arm_dir(out, f"c{c}", h, m)
                        if (d / "final_R.npy").exists():
                            print(f"[{key}] done before; skipped", flush=True)
                            continue
                        resumable = d.exists() and any((d / f).exists() for f in ("ckpt.npz", "march_ckpt.npz", "poses_01.npy", "ref_00.hdf",
                                                                                "passes_ckpt.npz", "pass1"))
                        if d.exists() and not resumable:
                            shutil.rmtree(d)
                        d.mkdir(parents=True, exist_ok=True)
                        naming.write_arm_config(d, "sfsc-eman2-simulated", dataset, f"c{c}", h, m)   # what this arm is
                        if resumable:
                            print(f"[{key}] a checkpoint exists: resuming", flush=True)
                        print(f"[{key}] {len(Ph)} particles ({len(sel)} of the cluster's {h}-half), start {time.strftime('%H:%M')}", flush=True)
                        t0 = time.time()
                        R, info = run_eman2(Ph, d, threads, eman_iters, logs / f"c{c}_{h}_eman2.log", settle=settle, run=settle_run)
                        np.save(d / "final_R.npy", np.asarray(R))
                        np.save(d / "particle_index.npy", sel)
                        r = dict(cluster=c, half=h, method=m, dataset=dataset, n=len(Ph), particle_index_within_cluster=sel.tolist(),
                                 ids=[ids[i] for i in sel], wall_minutes=(time.time() - t0) / 60, shared_machine=True, **info)
                        oc.dump(d / "record.json", r)
                        rec = collect(out)
                        print(f"[{key}] done in {rec[key]['wall_minutes']:.1f} min: "
                              + ", ".join(f"{k} {v}" for k, v in info.items() if k in ("K", "accepted", "evaluations", "iterations")), flush=True)
            rec = collect(out)
            L = [f"# Five-cluster benchmark, alignment stage, {dataset} (generated by five_cluster_align.py)\n",
                 "Wall times since 18 Oct are measured on a shared machine.\n",
                 "| cell | n | wall (min) | K | accepted / evaluations | how it stopped | EMAN2 translation median (vox) |", "|---|---|---|---|---|---|---|"]
            for key, r in rec.items():
                if key.startswith("_"):
                    continue
                tr = r.get("trajectory")
                how = r.get("stop_reason") or ("HIT THE CAP (flagged)" if r.get("hit_cap") else ("own rule" if "hit_cap" in r else ""))
                L.append(f"| {key} | {r['n']} | {r['wall_minutes']:.1f} | {r.get('K', '')} | "
                         + (f"{r['accepted']} / {r['evaluations']}" if "accepted" in r else f"{r.get('iterations', '')} iterations")
                         + f" | {how}" + (f" | {tr[-1]['translation_median_vox']:.2f} |" if tr else " | |"))
            (out / "align.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    if scratch is None:
        __import__("importlib").import_module("sfsc_refine.utils.figures").draw(out)          # every run gets its figures
    print(f"output -> {out}")


if __name__ == "__main__":
    main()
