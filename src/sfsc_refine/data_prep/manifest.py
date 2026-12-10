#!/usr/bin/env python3
"""Checksums of every input file the runs read, so that a result can be tied to the exact data.

Read-only on the data folder. Covers, for the 10- and 40-degree data sets (the suite of
objective.shell_sfsc.SUITE): the particle files of the cluster and group used (all of them, in the order the loader reads
them), the shared wedge mask, data_config.json (the ground-truth angles), and the ground-truth maps. Also records the mask's
analytic description and the size and modification time of each file.

    python -m sfsc_refine.data_prep.manifest            # writes docs/data_manifest.json
    python -m sfsc_refine.data_prep.manifest --check    # recompute and compare; exit 1 on any difference

A changed or substituted file is detected by its md5. This matters because a different simulation realisation, or a
transposed copy of the wedge mask, is not visible from file names or summary statistics.
"""
import hashlib
import json
import os
import sys

from sfsc_refine import config
from sfsc_refine.io import datasets as dataset_specs
from sfsc_refine.objective import shell_sfsc as oc
from sfsc_refine.utils.errors import program

OUT = str(config.REPO_ROOT / "docs" / "data_manifest.json")


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def entry(p):
    st = os.stat(p)
    return dict(path=p, md5=md5(p), bytes=st.st_size, mtime=st.st_mtime)


def build():
    rec = dict(note="md5 of every input file; regenerate with python3 data_manifest.py", datasets={})
    masks = set()
    for ds, s in oc.SUITE.items():
        spec = dataset_specs.get(ds)
        d = os.path.join(spec.root, "subtomograms", str(s["cluster"]), str(s["group"]))
        files = sorted((f for f in os.listdir(d) if f.endswith(".mrc")), key=lambda x: int(x.split(".")[0]))
        gt = os.path.join(spec.root, "ground_truth")
        rec["datasets"][ds] = dict(
            root=spec.root, cluster=s["cluster"], group=s["group"],
            particles=[entry(os.path.join(d, f)) for f in files],
            data_config=entry(os.path.join(spec.root, "data_config.json")),
            ground_truth_maps=[entry(os.path.join(gt, f)) for f in sorted(os.listdir(gt)) if f.endswith(".mrc")]
            if os.path.isdir(gt) else [],
            mask=spec.mask_path)
        masks.add(spec.mask_path)
    rec["masks"] = {m: dict(entry(m), description="atan2(|xi_0|, |xi_2|) <= 60 deg and |xi| <= 45.5; "
                                                  "tilt axis = array axis 1 (characterised 25 Sep)") for m in masks}
    return rec


from sfsc_refine.utils.cli import Options                       # noqa: E402

# every option main reads (tests/cpu/test_cli.py checks this); anything else stops the program
OPTIONS = Options(flags=("check",),
                  prog="sfsc-data-manifest")


@program
def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    OPTIONS.check()                           # stops on an unknown or malformed option
    new = build()
    if "--check" in sys.argv:
        old = json.load(open(OUT))
        diff = []
        for ds in new["datasets"]:
            for kind in ("particles", "ground_truth_maps"):
                a = {e["path"]: e["md5"] for e in old["datasets"][ds][kind]}
                b = {e["path"]: e["md5"] for e in new["datasets"][ds][kind]}
                diff += [p for p in set(a) | set(b) if a.get(p) != b.get(p)]
            if old["datasets"][ds]["data_config"]["md5"] != new["datasets"][ds]["data_config"]["md5"]:
                diff.append(new["datasets"][ds]["data_config"]["path"])
        diff += [m for m in new["masks"] if old["masks"].get(m, {}).get("md5") != new["masks"][m]["md5"]]
        print("data unchanged" if not diff else "CHANGED:\n  " + "\n  ".join(sorted(diff)))
        sys.exit(1 if diff else 0)
    with open(OUT, "w") as f:
        json.dump(new, f, indent=1)
    n = sum(len(v["particles"]) + len(v["ground_truth_maps"]) + 1 for v in new["datasets"].values()) + len(new["masks"])
    print(f"wrote {OUT}: {n} files")


if __name__ == "__main__":
    main()
