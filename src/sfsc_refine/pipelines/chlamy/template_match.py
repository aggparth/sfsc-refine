#!/usr/bin/env python3
"""Template matching for the Chlamydomonas (EMPIAR-11830) tomograms with pytom-match-pick, as TomoGuide (tomoguide.github.io,
04-template-matching) and Matcha (arXiv 2603.15285, Sec. 4.2: "picked by template matching using pytom-match-pick, following the
TomoGuide workflow"). Runs on a GPU.

  template  TomoGuide's cytosolic ribosome, <data>/external_refs/tomoguide_TM/Cytoribo_box72-inv.mrc (74^3 at 7.735 A) and
            Cytoribo_mask.mrc, rescaled to the bin-4 tomograms' 7.64 A, box 84 (TomoGuide: relion_image_handler
            --rescale_angpix 7.64 --new_box 84 --force_header_angpix 7.64; RELION keeps the even box 74, i.e. 7.735 A, pads to
            84 and only the header says 7.64: a 1.2 % scale mismatch, as in TomoGuide's own command; kept for faithfulness)
  match     pytom_match_template.py per tomogram: --relion5-tomograms-star (tilt angles, defocus, dose, per-tilt weighting from
            RELION) --voxel-size-angstrom 7.64 -s 2 2 1 --random-phase-correction --rng-seed 69 --non-spherical-mask
            --tomogram-ctf-model phase-flip --high-pass 400 --angular-search 7 -g 0
  extract   pytom_extract_candidates.py -n 800 --particle-diameter 300 -c -1 --relion5-compat; pytom_merge_stars.py -> one star
<data> is config.get("data"). pytom-match-pick 0.14.1 runs in the environment given by the pytom_bin setting (PYTHONNOUSERSITE=1).

    python -m sfsc_refine.pipelines.chlamy.template_match --project=PROJECT --tomograms=Tomograms/jobNNN/tomograms.star
           [--stage=template|match|extract|all] [--dry]
--stage=template only rescales the template and mask (CPU). --dry prints the commands (it still writes the input copies below).

pytom_tm 0.14.1 (io.parse_relion5_star_data) ignores the folder in rlnTomoTiltSeriesStarFile and reads
<folder of the --relion5-tomograms-star file>/tilt_series/<name>. RELION 5 writes the tilt-series stars of a reconstruction made
from a tilt selection under Tomograms/jobNNN/TiltSelection/<selection>/tilt_series/, so pytom would not find them there.
tm_input() copies the tomograms star and every tilt-series star, unchanged, into <project>/TemplateMatching/relion5_input/
(+ tilt_series/) and pytom is given that copy. pytom itself is not changed.
"""
import os
import shutil
import subprocess
import sys
from sfsc_refine import config
from sfsc_refine.utils.errors import CommandFailed, UserError, program

TM = os.path.join(config.get("data"), "external_refs", "tomoguide_TM")
PYT = config.get("pytom_bin")
ENV = dict(os.environ, PYTHONNOUSERSITE="1", PATH=os.pathsep.join(filter(None, [PYT, os.environ["PATH"]])))


def arg(name, default=None):
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return default


def run(cmd, dry, cwd=None):
    print(("[dry] " if dry else "") + " ".join(cmd), flush=True)
    if not dry:
        r = subprocess.run(cmd, env=ENV, cwd=cwd)
        if r.returncode != 0:
            raise CommandFailed(f"failed: {' '.join(cmd)}")


def tomograms(proj, star):
    from sfsc_refine.io import relion5 as rio
    b = rio.read_star(os.path.join(proj, star))
    g = rio.block(b, "global")
    names = rio.column(g, "rlnTomoName")
    files = rio.column(g, "rlnTomoReconstructedTomogram")
    return list(zip(names, files))


def tm_input(proj, star):
    """The tomograms star and its tilt-series stars, copied unchanged into <proj>/TemplateMatching/relion5_input/ in the layout pytom
    reads (tilt_series/<name>.star beside tomograms.star). Returns the copy of the tomograms star."""
    from sfsc_refine.io import relion5 as rio
    src = os.path.join(proj, star)
    dst = os.path.join(proj, "TemplateMatching", "relion5_input")
    os.makedirs(os.path.join(dst, "tilt_series"), exist_ok=True)
    g = rio.block(rio.read_star(src), "global")
    ts = rio.column(g, "rlnTomoTiltSeriesStarFile")
    if len({os.path.basename(t) for t in ts}) != len(ts):
        raise UserError(f"tilt-series star names not unique: {ts}")
    for t in ts:
        f = t if os.path.isabs(t) else os.path.join(proj, t)
        if not os.path.exists(f):
            raise UserError(f"tilt-series star file missing: {f}")
        shutil.copyfile(f, os.path.join(dst, "tilt_series", os.path.basename(t)))
    shutil.copyfile(src, os.path.join(dst, "tomograms.star"))
    print(f"pytom input: {dst} (tomograms.star + {len(ts)} tilt-series stars)", flush=True)
    return os.path.join(dst, "tomograms.star")


from sfsc_refine.utils.cli import Options                       # noqa: E402

# every option main reads (tests/cpu/test_cli.py checks this); anything else stops the program
OPTIONS = Options(values=("project", "stage", "tomograms"),
                  flags=("dry",),
                  prog="sfsc-chlamy-template-match")


@program
def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    OPTIONS.check()                           # stops on an unknown or malformed option
    proj, dry, stage = arg("project"), "--dry" in sys.argv, arg("stage", "all")
    if stage in ("match", "extract", "all"):
        config.require("pytom_bin")
    out_t = os.path.join(TM, "rescaled_7.64_box84")
    os.makedirs(out_t, exist_ok=True)
    tpl, msk = os.path.join(out_t, "Cytoribo_box84-inv_7.64.mrc"), os.path.join(out_t, "Cytoribo_mask_box84_7.64.mrc")
    if stage in ("template", "all"):
        for src, dst in ((os.path.join(TM, "Cytoribo_box72-inv.mrc"), tpl), (os.path.join(TM, "Cytoribo_mask.mrc"), msk)):
            run(["relion_image_handler", "--i", src, "--o", dst, "--rescale_angpix", "7.64", "--new_box", "84", "--force_header_angpix", "7.64"], dry)
    if stage in ("match", "extract", "all"):
        star = arg("tomograms")
        tm_dir = os.path.join(proj, "TemplateMatching")
        ts_star = tm_input(proj, star) if stage in ("match", "all") else None
        for name, tomo in tomograms(proj, star):
            d = os.path.join(tm_dir, name)
            os.makedirs(d, exist_ok=True)
            if stage in ("match", "all"):
                run(["pytom_match_template.py", "-t", tpl, "-m", msk, "-v", os.path.join(proj, tomo), "-d", d,
                     "--relion5-tomograms-star", ts_star, "--voxel-size-angstrom", "7.64", "-s", "2", "2", "1",
                     "--random-phase-correction", "--rng-seed", "69", "--non-spherical-mask", "--tomogram-ctf-model", "phase-flip",
                     "--high-pass", "400", "--angular-search", "7", "-g", "0"], dry)
            if stage in ("extract", "all"):
                job = os.path.join(d, os.path.splitext(os.path.basename(tomo))[0] + "_job.json")
                run(["pytom_extract_candidates.py", "-j", job, "-n", "800", "--particle-diameter", "300", "-c", "-1", "--relion5-compat"], dry)
        if stage in ("extract", "all"):
            import glob
            stars = sorted(glob.glob(os.path.join(tm_dir, "*", "*_particles.star")))
            if not (stars or dry):
                raise UserError(f"no *_particles.star under {tm_dir}")
            run(["pytom_merge_stars.py", "-i"] + (stars or [os.path.join(tm_dir, "<tomo>", "<tomo>_particles.star")])
                + ["-o", os.path.join(tm_dir, "all_particles.star"), "--relion5-compat"], dry)


if __name__ == "__main__":
    main()
