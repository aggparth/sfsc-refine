#!/usr/bin/env python3
"""RELION 3D auto-refine as a baseline on the simulated five-protein sets, plus the RELION angle / origin conversions.

The route is RELION's subtomogram averaging with a 3D CTF (contrast transfer function) volume per particle (Bharat et al. 2015,
Structure, doi:10.1016/j.str.2015.06.026; Bharat & Scheres 2016, Nat Protoc, doi:10.1038/nprot.2016.124); here the volume is
the wedge. RELION 5.0 on the CPU only: this build's GPU path fails on 3D particles (with the wedge the iteration-1 half maps are
NaN, the "accuracy" estimate is 0.05 deg and iteration 2 stops with "No orientation was found as better than any other"; without
the wedge there is a segmentation fault in MlOptimiserCuda::precalculateShiftedImagesCtfsAndInvSigma2s; --skip_subtomo_multi and
--ctf3d_not_squared change nothing). The same job on the CPU gives finite maps and an accuracy of 2.39 deg.

The module provides the conversions between RELION's (rlnAngleRot, rlnAngleTilt, rlnAnglePsi, rlnOrigin{X,Y,Z}Angst) and our
(R, tau) (`relion_matrix`, `relion_angles`, `ours_from_relion`), the star / mrc writers and readers (`write_star`,
`read_star_block`, `write_vol`, `sha256`), the RELION settings (`DEFAULTS`, `N`, `APIX`), and `main`, which runs the baseline.

Per protein (cluster): the 500 particles of `pipelines.simulated_eman2.load_cluster`, clipped from 91^3 to 90^3 (the last plane on
each axis, as for EMAN2; RELION needs an even box; the centre stays at index 45), 4 A per voxel (the simulation's `spacing: 4`).
Halves: `pipelines.simulated_eman2.halves` (A = even, B = odd index within the cluster) as rlnRandomSubset 1 and 2, so RELION's
own gold-standard halves are our A and B; one relion_refine run gives both halves' poses.
Start (--start):
  average  the plain average of the 500 particles at identity (as EMAN2's reference_0); the main comparison
  truth    the true map (`io.datasets.truth_map`), a labelled extra (an upper bound; not possible on real data)
Settings: RELION's own defaults for 3D auto-refine (relion_pipeliner --addJob relion.refine3d: ini_high 60 A, sampling 7.5 deg,
local searches from 1.8 deg, offset range 5 / step 1 pixel (GUI values; the pipeline passes them as --healpix_order 2,
--auto_local_healpix_order 4, --offset_step 2 with --oversampling 1, see src/pipeline_jobs.cpp), zero mask, CTF correction on,
reference not on the absolute greyscale), particle diameter 320 A (the GUI's 200 is a placeholder). Not tuned. The one other
difference from the pipeline's default command: its default "Resize reference if needed? Yes" adds --trust_ref_size, omitted here
(no effect: the reference and the particles are written at the same box and voxel size).

Conventions (determined with synthetic particles of known rotation and shift):
  angles   RELION's matrix A(rot, tilt, psi) = P_REV R P_REV for our pose R (P_REV reverses the array axes); 0.999 FSC mean
           against 0.42 for the runner-up of the 48 signed decodings
  origins  (rlnOriginX, Y, Z)Angst = -(d2, d1, d0) * 4 for content moved by +d voxels along our array axes; 0.999 against
           0.889; so our shift (reference frame; d = R tau undoes it) is tau = R^T (Z, Y, X) / 4
  wedge    rlnCtfImage = the wedge mask clipped to 90^3 as stored (zero frequency at index 45): reconstruction from the
           true poses 0.564 against 0.548 without it and 0.455 with axes 0 and 2 swapped
Output per half: c<c>/<h>/<method>/final_R.npy, final_tau.npy, particle_index.npy, record.json (method relion or
relion_truth), and align.json, in the layout of `pipelines.simulated_eman2`, so RELION is scored like the other methods (maps
built by
`fsc.wedge_average` with the shifts applied; FSC in A).

RELION can run on another machine (the RELION machine of the settings `relion_host` and `relion_runs`). --prepare-only writes
each cluster's inputs exactly as a normal run does, plus SHA256SUMS (inputs) and command.txt (the relion_refine command), and
runs nothing. After the run folder's run/ has come back, --imported-from=WHERE (with --resume) checks the inputs against
SHA256SUMS (they are not rewritten: mrcfile stamps the time into each header), requires run/run_data.star, runs nothing and
converts as usual. --relion-build=TEXT names the RELION that ran (provenance and records).

    python -m sfsc_refine.relion.baseline --dataset=cone10 [--start=average|truth] [--clusters=0,1,2,3,4] [--mpi=3] [--threads=8]
        [--gpu=none|0] [--resume=RUN] [--scratch=DIR] [--n=N (smoke tests: first N per half)] [--iter=N]
        [--prepare-only | --imported-from=WHERE] [--relion-build=TEXT]
Output: results/<date>/Run_relion-align_<stamp>/
"""
import os
import subprocess
import sys
import time

import numpy as np
from sfsc_refine import config
from sfsc_refine import naming
from sfsc_refine.utils.errors import UserError, program

N = 90
APIX = 4.0
P_REV = np.eye(3)[[2, 1, 0]]
DEFAULTS = ["--auto_refine", "--split_random_halves", "--firstiter_cc", "--ini_high", "60", "--dont_combine_weights_via_disc",
            "--pool", "3", "--pad", "2", "--ctf", "--particle_diameter", "320", "--flatten_solvent", "--zero_mask", "--oversampling", "1",
            "--healpix_order", "2", "--auto_local_healpix_order", "4", "--offset_range", "5", "--offset_step", "2", "--sym", "C1",
            "--low_resol_join_halves", "40", "--norm", "--scale"]


def relion_matrix(rot, tilt, psi):
    """RELION's Euler_angles2matrix (euler.cpp), degrees."""
    a, b, g = np.radians([rot, tilt, psi])
    ca, sa, cb, sb, cg, sg = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(g), np.sin(g)
    cc, cs, sc, ss = cb * ca, cb * sa, sb * ca, sb * sa
    return np.array([[cg * cc - sg * sa, cg * cs + sg * ca, -cg * sb], [-sg * cc - cg * sa, -sg * cs + cg * ca, sg * sb], [sc, ss, cb]])


def relion_angles(A):
    """The inverse of relion_matrix (rot, tilt, psi in degrees)."""
    tilt = np.degrees(np.arccos(np.clip(A[2, 2], -1, 1)))
    if abs(np.sin(np.radians(tilt))) > 1e-6:
        return np.degrees(np.arctan2(A[2, 1], A[2, 0])), tilt, np.degrees(np.arctan2(A[1, 2], -A[0, 2]))
    return 0.0, tilt, np.degrees(np.arctan2(-A[1, 0], A[0, 0]) if A[2, 2] > 0 else np.arctan2(A[1, 0], -A[0, 0]))


def ours_from_relion(rot, tilt, psi, ox, oy, oz):
    """(R, tau) in our convention from RELION's angles and origins (A) (module docstring)."""
    R = P_REV @ relion_matrix(rot, tilt, psi) @ P_REV
    return R, R.T @ (np.array([oz, oy, ox]) / APIX)


def write_vol(f, v):
    import mrcfile
    with mrcfile.new(str(f), overwrite=True) as m:
        m.set_data(np.asarray(v, dtype=np.float32))
        m.voxel_size = APIX


def sha256(f):
    import hashlib
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_star(f, rows, cols):
    L = ["# version 50001", "", "data_optics", "", "loop_", "_rlnOpticsGroup #1", "_rlnOpticsGroupName #2", "_rlnVoltage #3",
         "_rlnSphericalAberration #4", "_rlnAmplitudeContrast #5", "_rlnImagePixelSize #6", "_rlnImageSize #7",
         "_rlnImageDimensionality #8", f"1 opticsGroup1 300.0 2.7 0.1 {APIX} {N} 3", "", "data_particles", "", "loop_"]
    L += [f"_{c} #{i + 1}" for i, c in enumerate(cols)] + [" ".join(str(x) for x in r) for r in rows]
    open(f, "w").write("\n".join(L) + "\n")


def read_star_block(f, block):
    """data_<block> as a list of dicts (strings): the rows of its loop, or one dict of its key-value pairs."""
    lines = open(f).read().splitlines()
    i = lines.index(f"data_{block}")
    cols, rows, kv, loop = [], [], {}, False
    for ln in lines[i + 1:]:
        s = ln.strip()
        if s.startswith("data_"):
            break
        if s.startswith("loop_"):
            loop = True
        elif s.startswith("_rln"):
            if loop:
                cols.append(s.split()[0][1:])
            else:
                kv[s.split()[0][1:]] = s.split()[1]
        elif cols and s and not s.startswith("#"):
            rows.append(dict(zip(cols, s.split())))
    return rows if loop else [kv]


from sfsc_refine.utils.cli import Options                       # noqa: E402

# every option main reads (tests/cpu/test_cli.py checks this); anything else stops the program
OPTIONS = Options(values=("scratch", "dataset", "start", "clusters", "n", "mpi", "threads", "gpu", "imported-from",
                          "relion-build", "resume", "iter"),
                  flags=("prepare-only", "allow-dirty"),
                  prog="sfsc-relion-baseline")


@program
def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    OPTIONS.check()                           # stops on an unknown or malformed option
    from sfsc_refine.io import datasets as dataset_specs
    from sfsc_refine.pipelines import simulated_eman2 as fca
    from sfsc_refine.objective import shell_sfsc as oc
    from sfsc_refine.utils import provenance as provenance
    from sfsc_refine.utils import paths as runs
    from sfsc_refine.io.mrc import READ_mrc
    args = dict(a.lstrip("-").split("=", 1) for a in sys.argv[1:] if "=" in a)
    scratch = args.get("scratch")
    dataset = args.get("dataset", "cone10")
    start = args.get("start", "average")
    if start not in ("average", "truth"):
        raise UserError(f"--start={start}: average or truth")
    method = "relion" if start == "average" else "relion_truth"
    clusters = [int(x) for x in args.get("clusters", "0,1,2,3,4").split(",")]
    n_half = int(args["n"]) if "n" in args else None
    mpi, threads, gpu = int(args.get("mpi", 3)), args.get("threads", "8"), args.get("gpu", "none")     # CPU: see the docstring
    prepare, imported, build = "--prepare-only" in sys.argv, args.get("imported-from"), args.get("relion-build")
    if prepare and imported:
        raise UserError("--prepare-only or --imported-from, not both")
    provenance.require_clean_tree("--allow-dirty" in sys.argv or scratch is not None)
    if "resume" in args:
        out = runs.RESULTS_HOME / args["resume"] if not os.path.isabs(args["resume"]) else __import__("pathlib").Path(args["resume"])
    else:
        out, _ = oc.run_folder("relion-align", scratch=scratch)
        if scratch is None:
            oc.write_provenance(str(out), [config.package_file(__file__), "pipelines/simulated_eman2.py", "io/datasets.py"],
                                dict(dataset=dataset, start=start, clusters=clusters, mpi=mpi, threads=threads, gpu=gpu,
                                     relion=build or subprocess.run(["relion_refine", "--version"], capture_output=True, text=True).stdout.strip(),
                                     command=["relion_refine_mpi"] + DEFAULTS, prepare_only=prepare))
    wedge = READ_mrc(dataset_specs.WEDGE_MASK).astype(np.float64)[:N, :N, :N]
    for c in clusters:
        if all((naming.arm_dir(out, f"c{c}", h, method) / "final_R.npy").exists() for h in ("A", "B")):
            print(f"[c{c}] done before; skipped", flush=True)
            continue
        for h in ("A", "B"):                                    # what these arms are (both made by one RELION run)
            naming.write_arm_config(naming.arm_dir(out, f"c{c}", h, method), "sfsc-relion-baseline", dataset, f"c{c}", h,
                                    method)
        t0 = time.time()
        P, _, ids = fca.load_cluster(c, dataset=dataset)
        H = fca.halves(len(P))
        if n_half is not None:
            H = {h: v[:n_half] for h, v in H.items()}
        d = out / f"c{c}" / f"relion_{start}"
        sel = np.concatenate([H["A"], H["B"]])
        cmd = (["mpirun", "-n", str(mpi), "relion_refine_mpi"] if mpi > 1 else ["relion_refine"]) + \
              ["--i", "particles.star", "--ref", "ref.mrc", "--o", "run/run", "--j", threads] + DEFAULTS + \
              (["--gpu", gpu] if gpu != "none" else []) + (["--iter", args["iter"]] if "iter" in args else [])
        if imported is None:
            (d / "parts").mkdir(parents=True, exist_ok=True)
            write_vol(d / "wedge.mrc", wedge)
            rows = []
            for h, sub in (("A", 1), ("B", 2)):
                for i in H[h]:
                    f = d / "parts" / f"p{i:03d}.mrc"
                    if not f.exists():
                        write_vol(f, P[i, :N, :N, :N])
                    rows.append((f"parts/p{i:03d}.mrc", "wedge.mrc", sub, 1))
            write_star(d / "particles.star", rows, ["rlnImageName", "rlnCtfImage", "rlnRandomSubset", "rlnOpticsGroup"])
            ref = P[sel, :N, :N, :N].mean(0) if start == "average" else dataset_specs.truth_map(dataset, c)[:N, :N, :N]
            write_vol(d / "ref.mrc", ref)
        if prepare:
            names = ["particles.star", "ref.mrc", "wedge.mrc"] + [r[0] for r in rows]
            (d / "SHA256SUMS").write_text("".join(f"{sha256(d / f)}  {f}\n" for f in names))
            (d / "command.txt").write_text(" ".join(cmd) + "\n")
            print(f"[c{c}] {method}: {len(sel)} particles; inputs prepared ({len(names)} files in SHA256SUMS), not run; {' '.join(cmd)}", flush=True)
            continue
        (d / "run").mkdir(exist_ok=True)
        if imported is not None:
            bad = [f for s, f in (l.split("  ", 1) for l in (d / "SHA256SUMS").read_text().splitlines()) if sha256(d / f) != s]
            if bad:
                raise SystemExit(f"[c{c}] import refused: {len(bad)} inputs differ from SHA256SUMS (first {bad[0]})")
            print(f"[c{c}] {method}: {len(sel)} particles; imported from {imported} (inputs match SHA256SUMS)", flush=True)
            p = subprocess.CompletedProcess(cmd, 0)
        else:
            print(f"[c{c}] {method}: {len(sel)} particles; {' '.join(cmd)}", flush=True)
            with open(d / "relion.log", "a") as lg:
                p = subprocess.run(cmd, cwd=d, stdout=lg, stderr=subprocess.STDOUT)
        final = d / "run" / "run_data.star"
        if p.returncode or not final.exists():
            raise SystemExit(f"[c{c}] relion_refine failed (exit {p.returncode}); see {d / 'relion.log'}")
        its = sorted(d.glob("run/run_it*_data.star"))
        got = {int(r["rlnImageName"].split("/p")[-1].split(".")[0]): r for r in read_star_block(final, "particles")}
        model = read_star_block(d / "run" / "run_model.star", "model_general") if (d / "run" / "run_model.star").exists() else []
        for h, sub in (("A", 1), ("B", 2)):
            hd = naming.arm_dir(out, f"c{c}", h, method)
            hd.mkdir(parents=True, exist_ok=True)
            R, T = [], []
            for i in H[h]:
                r = got[int(i)]
                if int(r["rlnRandomSubset"]) != sub:
                    raise UserError(f"particle {i}: rlnRandomSubset {r['rlnRandomSubset']}, expected {sub}: "
                                    "the RELION run used another half split")
                Ri, ti = ours_from_relion(*(float(r[k]) for k in ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi",
                                                                  "rlnOriginXAngst", "rlnOriginYAngst", "rlnOriginZAngst")))
                R.append(Ri)
                T.append(ti)
            np.save(hd / "final_R.npy", np.array(R))
            np.save(hd / "final_tau.npy", np.array(T))
            np.save(hd / "particle_index.npy", H[h])
            rec = dict(cluster=c, half=h, method=method, dataset=dataset, n=len(H[h]), particle_index_within_cluster=H[h].tolist(),
                       ids=[ids[i] for i in H[h]], wall_minutes=(time.time() - t0) / 60, wall_note="one RELION run for both halves",
                       shared_machine=True, iterations=len(its) - 1 if its else None, start=start, relion_folder=str(d.relative_to(out)),
                       relion_final_resolution_A=float(model[0]["rlnCurrentResolution"]) if model and "rlnCurrentResolution" in model[0] else None,
                       settings=DEFAULTS, box=N, apix=APIX, code="relion_align.py (relion_refine 5.0, 3D CTF = wedge)",
                       relion_build=build, imported_from=imported)
            oc.dump(hd / "record.json", rec)
        fca.collect(out)
        print(f"[c{c}] {method} done in {(time.time() - t0) / 60:.1f} min, {len(its) - 1 if its else '?'} iterations", flush=True)
    print(f"output -> {out}")


if __name__ == "__main__":
    main()
