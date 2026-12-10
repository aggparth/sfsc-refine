#!/usr/bin/env python3
"""RELION 5 project input for the Chlamydomonas (EMPIAR-11830) tilt series: links, mdocs and gain reference.

Reproduces TomoGuide's prepare_clean_rename.sh + python_organise.py layout (tomoguide.github.io, 02-dataset-software-resources)
for six tilt series without touching the downloaded files:
  <project>/rawdata/tomoNN[angle]_EER.eer   symbolic links to <data>/raw_empiar11830/<entry>/frames/*[angle]_EER.eer
  <project>/rawdata/tomoNN.mdoc             a copy of the entry's mdoc with every SubFramePath set to the link of the same angle
  <project>/rawdata/gainref1.gain           a copy of 01122021/gainref/*.gain (GainRef1)
  <project>/rawdata/prepare_manifest.json   what was linked, angles matched, sizes
<data> is config.get("data"). Entries and names: TomoGuide's GainRef1 map (GAIN1). Checks: every mdoc tilt has exactly one EER of
the same angle; every file has its manifest size (manifest_sizes.json). The project must be on a disk with symbolic links (not
a FAT file system).

    python -m sfsc_refine.pipelines.chlamy.prepare --project=PROJECT
"""
import json
import os
import re
import shutil
import sys
from sfsc_refine import config
from sfsc_refine.utils.errors import UserError, program

RAW = os.path.join(config.get("data"), "raw_empiar11830")
GAIN1 = {"06042022_BrnoKrios_Arctis_grid5_Position_12": "tomo50", "02122021_BrnoKrios_Arctis_lam2_pos2": "tomo37",
         "02122021_BrnoKrios_Arctis_lam1_pos8": "tomo35", "02122021_BrnoKrios_Arctis_lam1_pos6": "tomo34",
         "01122021_BrnoKrios_arctis_lam3_pos31": "tomo25", "01122021_BrnoKrios_arctis_lam3_pos29": "tomo24"}
BR = re.compile(r"\[(.+?)\]")


from sfsc_refine.utils.cli import Options                       # noqa: E402

# every option main reads (tests/cpu/test_cli.py checks this); anything else stops the program
OPTIONS = Options(values=("project",),
                  prog="sfsc-chlamy-prepare")


@program
def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    OPTIONS.check()                           # stops on an unknown or malformed option
    proj = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--project=")][0]
    out = os.path.join(proj, "rawdata")
    os.makedirs(out, exist_ok=True)
    sizes = dict((p, s) for p, s in json.load(open(os.path.join(RAW, "manifest_sizes.json"))))
    man = dict(source=RAW, entries={})
    for entry, name in GAIN1.items():
        fdir = os.path.join(RAW, entry, "frames")
        eers = {}
        for f in sorted(os.listdir(fdir)):
            if f.endswith("_EER.eer"):
                rel = f"{entry}/frames/{f}"
                if os.path.getsize(os.path.join(fdir, f)) != sizes[rel]:
                    raise UserError(f"incomplete: {rel}")
                ang = BR.search(f).group(1)
                if ang in eers:
                    raise UserError(f"two EER files with angle {ang} in {entry}")
                eers[ang] = os.path.join(fdir, f)
        mdocs = [f for f in os.listdir(os.path.join(RAW, entry)) if f.endswith(".mdoc")]
        if len(mdocs) != 1:
            raise UserError(f"{entry}: expected one .mdoc file, found {mdocs}")
        lines = open(os.path.join(RAW, entry, mdocs[0])).read().splitlines(keepends=True)
        used, new = set(), []
        for ln in lines:
            m = re.match(r"(\s*SubFramePath\s*=\s*)(.+?)(\s*)$", ln)
            if m:
                ang = BR.search(m.group(2)).group(1)
                if ang not in eers:
                    raise UserError(f"{entry}: mdoc angle {ang} has no EER file")
                link = os.path.join(out, f"{name}[{ang}]_EER.eer")
                if os.path.islink(link):
                    os.remove(link)
                os.symlink(eers[ang], link)
                used.add(ang)
                ln = f"{m.group(1)}{link}{m.group(3)}"
            new.append(ln)
        if used != set(eers):
            raise UserError(f"{entry}: EER angles not in the mdoc: {sorted(set(eers) - used)}")
        with open(os.path.join(out, f"{name}.mdoc"), "w") as f:
            f.writelines(new)
        man["entries"][entry] = dict(name=name, tilts=len(used), angles=sorted(used, key=float))
        print(f"{entry} -> {name}: {len(used)} tilts linked", flush=True)
    g = [f for f in os.listdir(os.path.join(RAW, "01122021", "gainref")) if f.endswith(".gain")]
    if len(g) != 1:
        raise UserError(f"expected one .gain file in 01122021/gainref, found {g}")
    shutil.copyfile(os.path.join(RAW, "01122021", "gainref", g[0]), os.path.join(out, "gainref1.gain"))
    man["gain"] = dict(source=g[0], copy="gainref1.gain")
    json.dump(man, open(os.path.join(out, "prepare_manifest.json"), "w"), indent=1)
    print("done ->", out)


if __name__ == "__main__":
    main()
