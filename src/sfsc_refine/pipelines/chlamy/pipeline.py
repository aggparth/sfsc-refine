#!/usr/bin/env python3
"""RELION 5 preprocessing driver for the Chlamydomonas (EMPIAR-11830) tilt series: motion correction to tomograms.

Stages, each a RELION 5 job in tomography mode (_rlnJobIsTomo 1) made from a template in <project>/job_templates with
relion_pipeliner --addJobFromStar, its input set to the previous stage's output, run with relion_pipeliner --RunJobs, and checked
(status Succeeded and the output file present) before the next stage:
  mc     motion correction (motioncorr_tomo.star: RELION's own, EER grouping 12, gain 1, float16, 1 x 1 patches)
  ctf    CTFFIND 4.1.14 on MotionCorr's power spectra (ctffind_tomo.star)
  align  IMOD patch tracking, 100 nm patches, 50 % overlap (aligntiltseries_imod.star)
  rec    tomograms at 7.64 A (bin 4) for template matching, --Fc --pre_weight --ctf --SNR 100 as TomoGuide
         (reconstructtomograms_bin4.star)
Tilt exclusion (TomoGuide: by eye in napari) is not done here. RELION's Python programs run in the environment given by the
relion5py_bin setting, with PYTHONNOUSERSITE=1 so that packages in the user site cannot shadow the environment's.

    python -m sfsc_refine.pipelines.chlamy.pipeline --project=PROJECT [--stages=mc,ctf,align,rec] [--from=<star>] [--dry]
--project: the local RELION project folder (the chlamy_project setting).
--from: the input of the first stage run (default Import/job001/tilt_series.star), to resume after a stage that succeeded.
--dry: the same job creation in a scratch copy of the pipeline (nothing runs; checks templates, inputs and output names).
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from sfsc_refine import config
from sfsc_refine.utils.errors import CommandFailed, program

STAGES = [("mc", "motioncorr_tomo.star", "input_star_mics", "corrected_tilt_series.star"),
          ("ctf", "ctffind_tomo.star", "input_star_mics", "tilt_series_ctf.star"),
          ("align", "aligntiltseries_imod.star", "in_tiltseries", "aligned_tilt_series.star"),
          ("rec", "reconstructtomograms_bin4.star", "in_tiltseries", "tomograms.star")]
FIRST_INPUT = "Import/job001/tilt_series.star"
ENV = dict(os.environ, PATH=os.pathsep.join(filter(None, [config.get("relion5py_bin"), os.environ["PATH"]])), PYTHONNOUSERSITE="1")


def arg(name, default=None):
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return default


def processes(proj):
    txt = open(os.path.join(proj, "default_pipeline.star")).read()
    blk = txt.split("data_pipeline_processes")[1].split("data_pipeline_nodes")[0]
    return [(l.split()[0], l.split()[-1]) for l in blk.splitlines() if re.match(r"\s*\S+/job\d+/\s", l)]


def set_option(template, key, value, out):
    lines, found = [], False
    for ln in open(template).read().splitlines():
        if ln.split() and ln.split()[0] == key:
            ln, found = f"{key} {value}", True
        lines.append(ln)
    assert found, f"{template}: no option {key}"
    open(out, "w").write("\n".join(lines) + "\n")


from sfsc_refine.utils.cli import Options                       # noqa: E402

# every option main reads (tests/cpu/test_cli.py checks this); anything else stops the program
OPTIONS = Options(values=("project", "stages", "from"),
                  flags=("dry",),
                  prog="sfsc-chlamy-pipeline")


@program
def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    OPTIONS.check()                           # stops on an unknown or malformed option
    config.require("relion5py_bin")
    proj = arg("project")
    dry = "--dry" in sys.argv
    stages = arg("stages", "mc,ctf,align,rec").split(",")
    work = proj
    if dry:
        work = tempfile.mkdtemp(prefix="chlamy_pipeline_dry_")
        shutil.copy(os.path.join(proj, "default_pipeline.star"), work)
        shutil.copytree(os.path.join(proj, "job_templates"), os.path.join(work, "job_templates"))
        for d in ("Import/job001",):
            os.makedirs(os.path.join(work, d), exist_ok=True)
            shutil.copy(os.path.join(proj, d, "job.star"), os.path.join(work, d))
        print("dry run in", work)
    inp = arg("from", FIRST_INPUT)
    for name, tmpl, key, outname in STAGES:
        if name not in stages:
            continue
        t = os.path.join(work, "job_templates", f"_run_{tmpl}")
        set_option(os.path.join(work, "job_templates", tmpl), key, inp, t)
        before = {p for p, _ in processes(work)}
        r = subprocess.run(["relion_pipeliner", "--addJobFromStar", t], cwd=work, env=ENV, capture_output=True, text=True)
        new = [p for p, _ in processes(work) if p not in before]
        if not (r.returncode == 0 and len(new) == 1):
            raise CommandFailed(f"{name}: job not added ({r.stdout[-300:]} {r.stderr[-300:]})")
        jobdir = new[0]
        if "_rlnJobIsTomo                           1" not in open(os.path.join(work, jobdir, "job.star")).read():
            raise CommandFailed(f"{jobdir}: not tomo")
        print(f"[{name}] {jobdir} added (input {inp})", flush=True)
        if not dry:
            subprocess.run(["relion_pipeliner", "--RunJobs", jobdir], cwd=work, env=ENV,
                           stdout=open(os.path.join(work, jobdir, "pipeliner_run.log"), "w"), stderr=subprocess.STDOUT)
            status = dict(processes(work))[jobdir]
            if not (status == "Succeeded" and os.path.exists(os.path.join(work, jobdir, outname))):
                raise CommandFailed(f"[{name}] {jobdir}: {status}")
            print(f"[{name}] {jobdir} succeeded", flush=True)
        inp = os.path.join(jobdir, outname)
    print("done" + (" (dry: nothing ran)" if dry else ""))


if __name__ == "__main__":
    main()
