"""Data sets as a file (src/sfsc_refine/datasets.json, io.datasets): the file gives exactly the specs and the real-set table the
code gave before 10 Dec (tests/data/datasets_before_10dec.json, recorded from that code with data=/DATA, source_data=/SOURCE);
the real sets' two behaviour fields give the decisions the code made from the set names; a user's file adds sets, and a name
clash, an unknown field or an unknown value stops the run; every data file of the package is installed with it."""
import json
import os
from pathlib import Path

import pytest

from sfsc_refine.io import datasets as ds

ROOT = Path(__file__).resolve().parents[2]
BEFORE = json.loads((ROOT / "tests" / "data" / "datasets_before_10dec.json").read_text())


@pytest.fixture
def roots(monkeypatch):
    monkeypatch.setattr(ds, "PROJECT_DATA", "/DATA")
    monkeypatch.setattr(ds, "DATA_ROOT", "/SOURCE")


def test_simulated_specs_as_before(roots):
    sets = ds.read_sets(extra="")
    assert sorted(sets["simulated"]) == sorted(BEFORE["simulated"])
    for name, e in sets["simulated"].items():
        s, b = ds.spec_of(name, e), BEFORE["simulated"][name]
        got = dict(cls=type(s).__name__, root=s.root, mask_path=s.mask_path, mirror=s.gt_mirror_axis0, clusters=s.clusters,
                   groups=s.groups, box=s.box, mask_mode=s.mask_mode, truth=s.has_gt_poses, notes=s.notes)
        assert got == b, name


def test_real_sets_as_before():
    real = ds.read_sets(extra="")["real"]
    assert {k: os.path.join("/DATA", e["folder"]) for k, e in real.items()} == BEFORE["real_sets"]


def old_save_relative(name):                    # pipelines/real_data.py before 10 Dec
    return name not in ("ribosome_unaligned", "ribosome_unaligned_flip2") and not name.startswith("ribosome_1400_")


def old_baseline_branch(name):                  # pipelines/real_baselines.py frame() before 10 Dec
    if name in ("ribosome_unaligned", "ribosome_unaligned_flip2", "apoferritin_free") or name.startswith(("ribosome_1400_", "empiar11843_")):
        return "as stored", False
    if name in ("ribosome_aligned", "ribosome_aligned_flip2"):
        return "ribosome full size", name == "ribosome_aligned_flip2"
    return "groel source", False                # every other name, ribosome_aligned_full included (it failed there)


@pytest.mark.parametrize("name", sorted(BEFORE["real_sets"]))
def test_real_set_decisions_as_the_names_made_them(name):
    e = ds.read_sets(extra="")["real"][name]
    assert e["save_relative_poses"] == old_save_relative(name)
    how, flip = old_baseline_branch(name)
    if name == "ribosome_aligned_full":         # the GroEL branch could not read it: now a clear stop
        assert e["baseline_particles"] is None
    else:
        assert (e["baseline_particles"], bool(e.get("baseline_flip_signs"))) == (how, flip)


def test_a_users_file(tmp_path, roots):
    f = tmp_path / "more.json"
    mine = dict(kind="simulated", root="/x/my_set", clusters=[0], groups=[0], box=65, mask="shared", mask_file="data:wedge_mask.mrc",
                truth_poses=False, mirror_axis0=False)
    f.write_text(json.dumps(dict(simulated=dict(my_set=mine), real=dict(my_real=dict(folder="mine", start_poses="identity",
                                                                                   save_relative_poses=False, baseline_particles=None)))))
    sets = ds.read_sets(extra=str(f))
    assert "cone10_loc10" in sets["simulated"] and ds.spec_of("my_set", sets["simulated"]["my_set"]).mask_path == "/DATA/wedge_mask.mrc"
    assert sets["real"]["my_real"]["folder"] == "mine"
    f.write_text(json.dumps(dict(simulated=dict(cone10_loc10=mine))))
    with pytest.raises(SystemExit, match="already has"):
        ds.read_sets(extra=str(f))
    f.write_text(json.dumps(dict(simulated=dict(x=dict(mine, boxx=1)))))
    with pytest.raises(SystemExit, match="unknown \\['boxx'\\]"):
        ds.read_sets(extra=str(f))
    f.write_text(json.dumps(dict(real=dict(y=dict(folder="y", start_poses="identity", save_relative_poses=False,
                                                  baseline_particles="as-stored")))))
    with pytest.raises(SystemExit, match="baseline_particles 'as-stored'"):
        ds.read_sets(extra=str(f))


def test_every_package_data_file_is_installed():
    import fnmatch
    import re
    text = (ROOT / "pyproject.toml").read_text()
    pats = json.loads("[" + re.search(r'^sfsc_refine = \[(.*)\]', text, flags=re.M).group(1) + "]")
    pkg = ROOT / "src" / "sfsc_refine"
    data = [p.relative_to(pkg).as_posix() for p in pkg.rglob("*") if p.is_file() and p.suffix not in (".py", ".pyc")
            and "__pycache__" not in p.parts]
    missing = [d for d in data if not any(fnmatch.fnmatch(d, pt) and ("/" in pt) == ("/" in d) for pt in pats)]
    assert not missing, f"not in [tool.setuptools.package-data]: {missing}"
