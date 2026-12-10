#!/usr/bin/env python3
"""RELION 5 steps for the Chlamydomonas set (EMPIAR-11830, tomograms tomo24 / 34 / 35 / 37 / 50), run on the RELION machine.

Each step is one job folder holding command.txt: the command RELION 5's GUI builds for that job type (pipeline_jobs.cpp,
getCommandsTomoSubtomoJob / getCommandsTomoReconPartJob of the 5.0.0 source; same option set in 5.0.1), with the GUI's
defaults (min_frames 1, no max dose, float16, 2D stacks, --j_out = --j, --j_in 1, C1) and TomoGuide's values (bin 4, box 84).
Cores: at most 48 (MPI processes x threads). The folders are written locally (commands()), copied to the run folder on the
RELION machine (settings relion_host and chlamy_relion_run), and run there in order by a chain script that calls
relion/scripts/relion_step.sh for each job (nice 10, CPU only, watchdog at MemAvailable < 80 GB); the chain stops at the
first failure. Chain files are named chain_<prefix or main>_<first step>.sh / .out.
  import   relion_tomo_import_coordinates on a list star (rlnTomoName + rlnTomoImportParticleFile -> pytom's star per
           tomogram; RELION reads pytom's rlnCenteredCoordinate*Angst columns directly and keeps the others)
  extract  relion_tomo_subtomo_mpi, 5 ranks x 9 threads (the MPI version splits by tomogram)
  recon    relion_tomo_reconstruct_particle_mpi, 4 ranks x 12 threads, from the extraction's optimisation set
  class1   Class3D, 1 class, alignment by local searches only (TomoGuide's "fast alignment using 3D classification with a
           single class"): reference = recon's merged.mrc, low-pass 50 A, mask diameter 570 A, E-step limited to 15.28 A
           (bin-4 Nyquist), offset range 2 / step 1 (pixels), 25 iterations, T = --T (default 1: RELION 5's GUI default for
           tomography; TomoGuide: try 0.5, 1, 2, 4). Not stated by TomoGuide, so RELION's GUI defaults: 7.5 deg sampling,
           local range 5 deg (--sigma_ang 5/3), reference not on absolute greyscale (--firstiter_cc), zero mask, pad 2,
           pool 3. relion_refine_mpi 4 ranks x 12 threads.
  class1_T0.5, class1_T2, class1_T4
           class1 with T = 0.5 / 2 / 4 -> Class3D/job012 / job013 / job014 (only --tau2_fudge and the job folder change)
  class6   Class3D, 6 classes, no alignment (TomoGuide): from class1's last iteration (its data star + class001 map),
           low-pass 25 A, other values as class1. Class selection is made by the user (--classes below).
  select   local: class6's run_it<iter>_data.star rows with rlnClassNumber in --classes -> Select/job006/particles.star
  mask     relion_mask_create on class6's map of --ref_class: low-pass 25 A, --ini_threshold --threshold, extend 3, soft
           edge 3 (GUI).
           --threshold=auto: the value keeping 34,945 voxels (the template mask's core) after the same low-pass
           (threshold_by_volume; recorded in the job folder's threshold.json).
           --ref_class=avg: the map is the particle-weighted average of the kept class maps (--classes; weights = particles
           per class in class6's data star), written as Select/job006/average_kept_classes.mrc (average_classes).
           --mask_blob=main: of the binarised map (low-passed value > threshold) only the largest 26-connected blob is kept
           (MaskCreate/job007/main_blob.mrc, 0 / 1; main_blob), and relion_mask_create runs on it with --ini_threshold 0.5
           and no low-pass (already applied), extend 3, soft edge 3; the same mask is also made locally while staging, as a
           check (local_mask_check, recorded in threshold.json).
  refine   Refine3D bin 4 (TomoGuide): reference = that class map (or the average with --ref_class=avg), low-pass 30 A,
           mask diameter 570 A, the mask, solvent-flattened FSC; local searches only = initial and local sampling the same
           (TomoGuide; value not stated: 7.5 deg, the GUI's initial default); offset range 5 / step 1 (GUI); --firstiter_cc,
           low_resol_join_halves 40 (GUI); 3 ranks x 16 threads
  post     relion_postprocess with the mask, B-factor -200 (TomoGuide)
  extract2 bin 2 (3.82 A), box 144, 3D pseudo-subtomograms (no --stack2d: the form the SFSC alignment reads), from
           Refine3D's poses
  recon2   Reconstruct particle at bin 2, box 144 -> half maps (rlnRandomSubset from Refine3D)

    python -m sfsc_refine.pipelines.chlamy.relion_steps --steps=import,extract,recon,class1,class6 --tomos=tomo24 \
        --prefix=test_tomo24 --iter=1 [--dry]
    python -m sfsc_refine.pipelines.chlamy.relion_steps --check=<prefix>
        (counts per step and timings, fetched from the RELION machine)
    python -m sfsc_refine.pipelines.chlamy.relion_steps --steps=select,mask,refine,post,extract2,recon2 \
        --classes=1,2,3,5,6 --ref_class=avg --threshold=auto --mask_blob=main [--T=1] [--refine_iter_max=N]
    python -m sfsc_refine.pipelines.chlamy.relion_steps --steps=class1_T0.5,class1_T2,class1_T4
--prefix=test_tomo24 --iter=1 --refine_iter_max=2 gives a test on one tomogram; --ref_class=<k> --threshold=X uses class k's
map with a given threshold.
"""
import os
import subprocess
import sys
import tempfile
from sfsc_refine import config
from sfsc_refine.utils.errors import UserError, program

HOST = config.get("relion_host")
RUN = config.get("chlamy_relion_run")
LOCAL = config.get("chlamy_project")
TOMOS = ["tomo24", "tomo34", "tomo35", "tomo37", "tomo50"]
TOMOSET = "Tomograms/job011/tomograms.star"
BOX, BIN = 84, 4
STEP_SH = str(config.PACKAGE_ROOT / "relion" / "scripts" / "relion_step.sh")


def relion_env_line():
    """The chain's line that tells relion_step.sh which file to source on the RELION machine (a leading ~/ becomes $HOME/)."""
    env = config.get("relion_env")
    env = "$HOME/" + env[2:] if env.startswith("~/") else env
    return f'export SFSC_RELION_ENV="{env}"\n'


def arg(name, default=None):
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return default


def tm_star(t):
    return f"TemplateMatching/{t}/rec_{t}_particles.star"


def rows(path):
    """Data rows of the last loop in a STAR file (pytom / RELION particle stars: one particle per row)."""
    n, inloop = 0, False
    for ln in open(path):
        s = ln.strip()
        if s.startswith("data_"):
            n, inloop = 0, False
        elif s.startswith("loop_"):
            inloop = True
        elif inloop and s and not s.startswith(("_", "#")):
            n += 1
    return n


AVG_NAME = "average_kept_classes.mrc"   # --ref_class=avg, in the Select job folder
BLOB_NAME = "main_blob.mrc"            # --mask_blob=main, in the MaskCreate job folder


def commands(prefix, tomos, T="1", iters=25, ref_class=1, threshold="0.02", refine_iter_max=None, mask_blob=None):
    p = f"{prefix}/" if prefix else ""
    imp, ext, rec, c1, c6 = f"{p}Import/job001", f"{p}Extract/job002", f"{p}Reconstruct/job003", f"{p}Class3D/job004", f"{p}Class3D/job005"
    sel, msk, ref, post, ext2, rec2 = (f"{p}Select/job006", f"{p}MaskCreate/job007", f"{p}Refine3D/job008", f"{p}PostProcess/job009",
                                       f"{p}Extract/job010", f"{p}Reconstruct/job011")
    cmap = f"{sel}/{AVG_NAME}" if str(ref_class) == "avg" else f"{c6}/run_it{iters:03d}_class{int(ref_class):03d}.mrc"
    if mask_blob == "main":       # the binarisation is already done (main_blob.mrc is 0 / 1): only RELION's extension and soft edge
        mask_cmd = (f"relion_mask_create --i {msk}/{BLOB_NAME} --o {msk}/mask.mrc --ini_threshold 0.5 --extend_inimask 3 "
                    "--width_soft_edge 3 --j 12")
    else:
        mask_cmd = (f"relion_mask_create --i {cmap} --o {msk}/mask.mrc --lowpass 25 --angpix 7.64 --ini_threshold {threshold} "
                    "--extend_inimask 3 --width_soft_edge 3 --j 12")
    cap = f" --auto_iter_max {refine_iter_max}" if refine_iter_max else ""
    rout = f"{ref}/run_it{int(refine_iter_max):03d}" if refine_iter_max else f"{ref}/run"   # a capped (test) refinement writes no final files
    refine = "mpirun --bind-to none -n 4 `which relion_refine_mpi`"
    common = (f"--dont_combine_weights_via_disc --pool 3 --pad 2 --ctf --iter {iters} --tau2_fudge {T} --particle_diameter 570 "
              "--flatten_solvent --zero_mask --strict_highres_exp 15.28")
    last = f"{c1}/run_it{iters:03d}"
    steps = {
        "import": (imp, f"relion_tomo_import_coordinates --i {imp}/in.star --o {imp}/"),
        "extract": (ext, f"mpirun --bind-to none -n 5 `which relion_tomo_subtomo_mpi` --p {imp}/particles.star --t {TOMOSET} --theme classic "
                         f"--o {ext}/ --b {BOX} --bin {BIN} --min_frames 1 --float16 --stack2d --j 9"),
        "recon": (rec, f"mpirun --bind-to none -n 4 `which relion_tomo_reconstruct_particle_mpi` --i {ext}/optimisation_set.star --theme classic "
                       f"--o {rec}/ --b {BOX} --bin {BIN} --j 12 --j_out 12 --j_in 1 --sym C1"),
        "class1": (c1, f"{refine} --o {c1}/run --ios {ext}/optimisation_set.star --ref {rec}/merged.mrc --firstiter_cc --trust_ref_size "
                       f"--ini_high 50 {common} --K 1 --oversampling 1 --healpix_order 2 --sigma_ang 1.66667 --offset_range 2 --offset_step 2 "
                       "--sym C1 --norm --scale --j 12"),
        "class6": (c6, f"{refine} --o {c6}/run --i {last}_data.star --tomograms {TOMOSET} --ref {last}_class001.mrc --firstiter_cc "
                       f"--trust_ref_size --ini_high 25 {common} --K 6 --skip_align --sym C1 --norm --scale --j 12"),
        "select": (sel, None),
        "mask": (msk, mask_cmd),
        "refine": (ref, f"mpirun --bind-to none -n 3 `which relion_refine_mpi` --o {ref}/run --auto_refine --split_random_halves "
                        f"--i {sel}/particles.star --tomograms {TOMOSET} --ref {cmap} --firstiter_cc --trust_ref_size --ini_high 30 "
                        "--dont_combine_weights_via_disc --pool 3 --pad 2 --ctf --particle_diameter 570 --flatten_solvent --zero_mask "
                        f"--solvent_mask {msk}/mask.mrc --solvent_correct_fsc --oversampling 1 --healpix_order 2 --auto_local_healpix_order 2 "
                        f"--offset_range 5 --offset_step 2 --sym C1 --low_resol_join_halves 40 --norm --scale --j 16{cap}"),
        "post": (post, f"relion_postprocess --mask {msk}/mask.mrc --i {rout}_half1_class001_unfil.mrc --o {post}/postprocess "
                       "--angpix 7.64 --adhoc_bfac -200"),
        "extract2": (ext2, f"mpirun --bind-to none -n 5 `which relion_tomo_subtomo_mpi` --p {rout}_data.star --t {TOMOSET} --theme classic "
                           f"--o {ext2}/ --b 144 --bin 2 --min_frames 1 --float16 --j 9"),
        "recon2": (rec2, f"mpirun --bind-to none -n 4 `which relion_tomo_reconstruct_particle_mpi` --i {ext2}/optimisation_set.star --theme classic "
                         f"--o {rec2}/ --b 144 --bin 2 --j 12 --j_out 12 --j_in 1 --sym C1"),
    }
    # the 1-class alignment job with TomoGuide's other T values (0.5, 1, 2, 4), each the class1 command with only --tau2_fudge and
    # the job folder changed
    for Tv, j in (("0.5", 12), ("2", 13), ("4", 14)):
        ck = f"{p}Class3D/job{j:03d}"
        c = steps["class1"][1]
        assert c.count(f"--o {c1}/run ") == 1 and c.count(f"--tau2_fudge {T} ") == 1
        steps[f"class1_T{Tv}"] = (ck, c.replace(f"--o {c1}/run ", f"--o {ck}/run ").replace(f"--tau2_fudge {T} ", f"--tau2_fudge {Tv} "))
    return steps


MASK_CORE_VOXELS = 34945    # template-matching mask Cytoribo_mask_box84_7.64.mrc > 0.99


def threshold_by_volume(map_path, work, lowpass=25.0, angpix=7.64, voxels=MASK_CORE_VOXELS):
    """The --ini_threshold at which relion_mask_create's binarisation (value > threshold after its
    low-pass, lowPassFilterMap with a 2-shell raised-cosine edge) keeps exactly `voxels` voxels: the map is low-passed by
    relion_image_handler (the same filter and edge), and the threshold is the midpoint between the voxels-th and (voxels + 1)-th
    largest values. Returns (threshold, record)."""
    import mrcfile
    import numpy as np
    lp = os.path.join(work, "lowpass25.mrc")
    subprocess.run(["relion_image_handler", "--i", map_path, "--o", lp, "--lowpass", str(lowpass), "--angpix", str(angpix)],
                   check=True, stdout=subprocess.DEVNULL)
    v = np.sort(np.asarray(mrcfile.open(lp, permissive=True).data, dtype=np.float64).ravel())[::-1]
    thr = 0.5 * (v[voxels - 1] + v[voxels])
    kept = int((v > thr).sum())
    assert kept == voxels, (kept, voxels)
    return float(thr), dict(rule="volume of the template-matching mask core (> 0.99)", voxels=voxels, kept=kept, threshold=float(thr),
                            lowpass_A=lowpass, angpix=angpix, map=map_path, map_max=float(v[0]), share_of_box=round(voxels / v.size, 4))


def write_like(path, data, like):
    """Write a float32 map with the voxel size and origin of the map `like`."""
    import mrcfile
    import numpy as np
    with mrcfile.open(like, permissive=True) as r:
        vs = (float(r.voxel_size.x), float(r.voxel_size.y), float(r.voxel_size.z))
        org = (float(r.header.origin.x), float(r.header.origin.y), float(r.header.origin.z))
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.asarray(data, dtype=np.float32))
        m.voxel_size = vs
        m.header.origin.x, m.header.origin.y, m.header.origin.z = org


def average_classes(maps, counts, out):
    """The particle-weighted average sum_k n_k V_k / sum_k n_k of the kept
    class maps (n_k = particles in class k at the last iteration). Returns the record."""
    import mrcfile
    import numpy as np
    ks = sorted(maps)
    n = np.array([counts[k] for k in ks], dtype=np.float64)
    assert n.sum() > 0, counts
    V = [np.asarray(mrcfile.open(maps[k], permissive=True).data, dtype=np.float64) for k in ks]
    assert all(v.shape == V[0].shape for v in V)
    write_like(out, sum(w * v for w, v in zip(n / n.sum(), V)), maps[ks[0]])
    return dict(rule="particle-weighted average of the kept class maps", classes=ks, particles={k: int(counts[k]) for k in ks},
                weights={k: round(float(w), 6) for k, w in zip(ks, n / n.sum())}, maps={k: maps[k] for k in ks})


def main_blob(lowpassed, thr, out, like):
    """relion_mask_create's binarisation of the low-passed map (value > thr),
    then only the largest 26-connected blob; written as a 0 / 1 map. Returns the record."""
    import mrcfile
    import numpy as np
    from scipy import ndimage as ndi
    lp = np.asarray(mrcfile.open(lowpassed, permissive=True).data, dtype=np.float64)
    B = lp > thr
    lab, n = ndi.label(B, structure=np.ones((3, 3, 3)))
    cnt = np.bincount(lab.ravel())
    cnt[0] = 0
    k = int(np.argmax(cnt))
    write_like(out, (lab == k).astype(np.float32), like)
    return dict(blob_rule="largest 26-connected blob of (low-passed map > threshold)", binarised_voxels=int(B.sum()), blobs=int(n),
                main_blob_voxels=int(cnt[k]), share_main=round(float(cnt[k] / B.sum()), 4))


def local_mask_check(blob, work):
    """The mask command's relion_mask_create (extend 3, soft edge 3) run here on the blob map: voxel counts of the result."""
    import mrcfile
    import numpy as np
    out = os.path.join(work, "mask_local_check.mrc")
    subprocess.run(["relion_mask_create", "--i", blob, "--o", out, "--ini_threshold", "0.5", "--extend_inimask", "3",
                    "--width_soft_edge", "3"], check=True, stdout=subprocess.DEVNULL)
    m = np.asarray(mrcfile.open(out, permissive=True).data, dtype=np.float64)
    return dict(local_mask_voxels_at_1=int((m > 0.999).sum()), local_mask_voxels_above_0=int((m > 1e-6).sum()),
                local_mask_sum=round(float(m.sum()), 1), local_mask_range=[float(m.min()), float(m.max())])


def select_rows(text, classes):
    """The STAR text with only the particles (data_particles loop) whose rlnClassNumber is in `classes`; other blocks unchanged."""
    out, block, cols, counts = [], None, [], {}
    for ln in text.splitlines():
        t = ln.split()
        if ln.startswith("data_"):
            block, cols = ln.strip(), []
        elif block == "data_particles" and ln.startswith("_rln"):
            cols.append(t[0])
        elif block == "data_particles" and cols and len(t) == len(cols):
            k = int(float(t[cols.index("_rlnClassNumber")]))
            counts[k] = counts.get(k, 0) + 1
            if k not in classes:
                continue
        out.append(ln)
    return "\n".join(out) + "\n", counts


from sfsc_refine.utils.cli import Options                       # noqa: E402

# every option main reads (tests/cpu/test_cli.py checks this); anything else stops the program
OPTIONS = Options(values=("check", "classes", "iter", "mask_blob", "prefix", "ref_class", "refine_iter_max", "steps",
                          "threshold", "tomos", "T"),
                  flags=("dry",),
                  prog="sfsc-chlamy-relion-steps")


@program
def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    OPTIONS.check()                           # stops on an unknown or malformed option
    config.require("relion_host", "chlamy_relion_run", "chlamy_project")
    if arg("check") is not None:
        return check(arg("check"))
    steps = arg("steps", "import,extract,recon").split(",")
    tomos = arg("tomos", ",".join(TOMOS)).split(",")
    prefix = arg("prefix", "")
    dry = "--dry" in sys.argv
    for t in tomos:   # template matching is finished for this tomogram: 800 picks, tomogram name known to the tomogram set
        n = rows(os.path.join(LOCAL, tm_star(t)))
        if n != 800:
            raise UserError(f"{t}: {n} picks in {tm_star(t)}")
        if f" {t} " not in " " + open(os.path.join(LOCAL, TOMOSET)).read().replace("\n", " ") + " ":
            raise UserError(f"{t} not in {TOMOSET}")
    stage = tempfile.mkdtemp(prefix="chlamy_steps_")    # copied to the run folder on the RELION machine
    work = tempfile.mkdtemp(prefix="chlamy_work_")      # local only (fetched maps, low-pass, checks)
    p_ = f"{prefix}/" if prefix else ""
    it_ = int(arg("iter", "25"))
    ref_class, mask_blob = arg("ref_class", "1"), arg("mask_blob")
    if mask_blob not in (None, "main"):
        raise UserError(f"--mask_blob={mask_blob}: only main (or leave it out)")
    threshold, trec, arec = arg("threshold", "0.02"), None, None
    if ref_class == "avg":                              # the particle-weighted average of the kept class maps
        if not arg("classes"):
            raise UserError("--ref_class=avg needs --classes")
        if "select" not in steps:
            raise UserError("--ref_class=avg is written into the Select job folder: run it with the select step")
        kept = sorted(int(x) for x in arg("classes").split(","))
        c6 = f"{p_}Class3D/job005"
        src = os.path.join(work, "class6_data.star")
        subprocess.run(["scp", "-q", f"{HOST}:{RUN}/{c6}/run_it{it_:03d}_data.star", src], check=True)
        _, counts = select_rows(open(src).read(), set(kept))
        maps = {}
        for k in kept:
            maps[k] = os.path.join(work, f"class{k:03d}.mrc")
            subprocess.run(["scp", "-q", f"{HOST}:{RUN}/{c6}/run_it{it_:03d}_class{k:03d}.mrc", maps[k]], check=True)
        os.makedirs(os.path.join(stage, p_ + "Select/job006"), exist_ok=True)
        avg_local = os.path.join(stage, p_ + "Select/job006", AVG_NAME)
        arec = average_classes(maps, {k: counts.get(k, 0) for k in kept}, avg_local)
        arec["maps"] = {k: f"{c6}/run_it{it_:03d}_class{k:03d}.mrc" for k in kept}
        import json
        json.dump(arec, open(avg_local.replace(".mrc", ".json"), "w"), indent=1)
        print(f"reference / mask map: {arec}")
    if "mask" in steps and threshold == "auto":         # the threshold from the template mask's core volume
        if ref_class == "avg":
            cm, local_map = f"{p_}Select/job006/{AVG_NAME}", avg_local
        else:
            cm = f"{p_}Class3D/job005/run_it{it_:03d}_class{int(ref_class):03d}.mrc"
            local_map = os.path.join(work, "ref_class.mrc")
            subprocess.run(["scp", "-q", f"{HOST}:{RUN}/{cm}", local_map], check=True)
        thr, trec = threshold_by_volume(local_map, work)
        trec["map"] = cm
        threshold = f"{thr:.9g}"
        print(f"mask threshold (item 14 rule): {threshold}; {trec}")
        if mask_blob == "main":                         # only the largest blob, then RELION's extension and soft edge
            os.makedirs(os.path.join(stage, p_ + "MaskCreate/job007"), exist_ok=True)
            blob = os.path.join(stage, p_ + "MaskCreate/job007", BLOB_NAME)
            trec.update(main_blob(os.path.join(work, "lowpass25.mrc"), thr, blob, local_map))
            trec.update(local_mask_check(blob, work))
            print(f"main blob and local mask check: {trec}")
    if not (mask_blob is None or "mask" not in steps or trec is not None):
        raise UserError("--mask_blob=main is built with --threshold=auto")
    cmds = commands(prefix, tomos, arg("T", "1"), it_, ref_class, threshold, arg("refine_iter_max"), mask_blob)
    jobs = []
    for s in steps:
        d, c = cmds[s]
        os.makedirs(os.path.join(stage, d), exist_ok=True)
        if s == "select":                       # local: fetch class6's last data star, keep the chosen classes
            classes = {int(x) for x in arg("classes").split(",")}
            c6 = d.replace("Select/job006", "Class3D/job005")
            src = os.path.join(stage, "class6_data.star")
            if not dry:
                subprocess.run(["scp", "-q", f"{HOST}:{RUN}/{c6}/run_it{int(arg('iter', '25')):03d}_data.star", src], check=True)
                txt, counts = select_rows(open(src).read(), classes)
                open(os.path.join(stage, d, "particles.star"), "w").write(txt)
                print(f"{d}: classes {sorted(classes)} kept; particles per class {dict(sorted(counts.items()))} -> "
                      f"{sum(v for k, v in counts.items() if k in classes)} kept")
            continue
        open(os.path.join(stage, d, "command.txt"), "w").write(c + "\n")
        if s == "mask" and trec is not None:
            import json
            json.dump(trec, open(os.path.join(stage, d, "threshold.json"), "w"), indent=1)
        if s == "import":
            open(os.path.join(stage, d, "in.star"), "w").write(
                "data_\nloop_\n_rlnTomoName #1\n_rlnTomoImportParticleFile #2\n" + "".join(f"{t} {tm_star(t)}\n" for t in tomos))
        jobs.append(d)
        print(f"{d}: {c}")
    chain = ("#!/bin/bash\n# Written by tools/chlamy_relion_steps.py: the steps in order; stop at the first failure.\ncd \"$(dirname \"$0\")\" || exit 1\n"
             + relion_env_line()
             + f"for j in {' '.join(jobs)}; do\n  echo \"$(date +%F_%T) start $j\"\n  bash relion_step.sh \"$j\" || "
             "{ echo \"$(date +%F_%T) FAILED $j\"; exit 1; }\n  echo \"$(date +%F_%T) done $j\"\ndone\necho \"$(date +%F_%T) chain done\"\n")
    name = f"chain_{prefix or 'main'}_{steps[0]}.sh"
    open(os.path.join(stage, name), "w").write(chain)
    if dry:
        print("dry: staged in", stage)
        return
    files = [tm_star(t) for t in tomos]
    subprocess.run(["rsync", "-a", "--relative"] + files + [f"{HOST}:{RUN}/"], cwd=LOCAL, check=True)
    subprocess.run(["rsync", "-a", STEP_SH, f"{stage}/", f"{HOST}:{RUN}/"], check=True)
    out = name.replace(".sh", ".out")
    # ( ... &) so that ssh returns at once; 'cd && setsid ... &' would put the whole list in a background subshell that keeps
    # ssh's channel open until the chain ends
    subprocess.run(["ssh", "-o", "BatchMode=yes", HOST, f"cd {RUN} && (setsid nohup bash {name} > {out} 2>&1 < /dev/null &) && echo started"], check=True)
    print(f"started {name} on {HOST}:{RUN} (log {out})")


def check(prefix):
    p = f"{prefix}/" if prefix else ""
    sh = (f"cd {RUN}; cat chain_{prefix or 'main'}*.out; for d in {p}Import/job001 {p}Extract/job002 {p}Reconstruct/job003 "
          f"{p}Class3D/job004 {p}Class3D/job005 {p}MaskCreate/job007 {p}Refine3D/job008 {p}PostProcess/job009 {p}Extract/job010 "
          f"{p}Reconstruct/job011; do "
          "echo \"== $d\"; cat $d/started.txt $d/status.txt $d/watchdog.txt 2>/dev/null; "
          "[ -s $d/particles.star ] && awk '/^data_particles/{f=1} f && NF>3 && $1 !~ /^_/' $d/particles.star | wc -l; "
          "ls $d/*.mrc 2>/dev/null; tail -2 $d/relion.log 2>/dev/null | cut -c1-160; done")
    subprocess.run(["ssh", "-o", "BatchMode=yes", HOST, sh])


if __name__ == "__main__":
    main()
