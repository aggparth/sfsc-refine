"""naming: the default patterns give the names used since 18 Oct 2026; other patterns build and parse; config.json; find_arm."""
import configparser
import json
import os
import time

import pytest

from sfsc_refine import config, naming
from sfsc_refine.utils import paths
from sfsc_refine.utils import run_folder as rf
from sfsc_refine.utils.errors import UserError

MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch, tmp_path):
    """No SFSC_* variables and no settings file: the defaults."""
    for k in list(os.environ):
        if k.startswith("SFSC_"):
            monkeypatch.delenv(k)
    monkeypatch.setenv("SFSC_CONFIG", str(tmp_path / "none.ini"))


def old_run_name(label, when):                      # utils.run_folder.run_folder_name before 10 Dec 2026
    stamp = time.strftime("%Y-%m-%d_", when) + time.strftime("%I%p", when).lstrip("0").lower()
    return f"Run_{label}_{stamp}"


def old_date_folder(iso):                           # utils.paths.date_folder before 10 Dec 2026
    y, m, d = iso.split("-")
    return f"{y}-{MONTHS[int(m) - 1]}-{d}"


@pytest.mark.parametrize("stamp", ["2026-12-10 00:30", "2026-12-10 09:59", "2026-12-10 12:05", "2026-12-10 15:00",
                                   "2026-01-01 23:59", "2027-02-28 11:00"])
def test_default_run_names_are_todays(stamp):
    when = time.strptime(stamp, "%Y-%m-%d %H:%M")
    for label in ("real-align", "five-cluster-align", "relion-score", "a_b+c"):
        assert naming.run_name(label, when) == old_run_name(label, when)
    assert rf.run_folder_name(["x", "y"], when=when) == old_run_name("x+y", when)
    assert rf.run_folder_name(list("abcd"), when=when) == old_run_name("4variants", when)


def test_default_day_folders_and_arms_are_todays(tmp_path):
    for m in range(1, 13):
        iso = f"2026-{m:02d}-07"
        assert naming.day_folder(iso) == paths.date_folder(iso) == old_date_folder(iso)
    for unit, half, method in (("c0", "A", "trans_fast"), ("c4", "B", "eman2"), ("ribosome_aligned", "A", "trans_x"),
                               ("ribosome_1400_n1400", "B", "relion_local"), ("cone10", "A", "eman2_rc_work")):
        assert naming.arm_dir(tmp_path, unit, half, method) == tmp_path / unit / half / method


def test_settings_defaults_agree():
    assert {k: config.TEXT[k] for k in naming.DEFAULT} == naming.DEFAULT
    p = configparser.ConfigParser(interpolation=None)
    p.read(config.REPO_ROOT / "config" / "paths.example.ini")
    assert {k: p["sfsc"][k] for k in naming.DEFAULT} == naming.DEFAULT


def test_parse_with_suffix_and_numeric_day():
    assert naming.parse_run("Run_real-align_2026-11-09_2am_b") == ("real-align", "2026-11-09")
    assert naming.match_run("Run_x_y_2026-11-09_12pm")["label"] == "x_y"
    assert naming.match_run("Run_x_2026-11-09_12pm")["hour"] == "12pm"
    assert naming.is_day_folder("2026-Nov-09") and naming.is_day_folder("2026-11-09") and not naming.is_day_folder("Nov")
    for bad in ("results_2026", "Run_x_2026-11-09", "Run_x_2026-11-09_13xm"):
        assert not naming.is_run_name(bad)
        with pytest.raises(ValueError):
            naming.parse_run(bad)


def test_other_patterns_build_parse_and_still_read_default_names(monkeypatch, tmp_path):
    monkeypatch.setenv("SFSC_RUN_FOLDER", "{yyyy}{mm}{dd}-{hour}-{label}")
    monkeypatch.setenv("SFSC_DAY_FOLDER", "{dd}.{mm}.{yyyy}")
    when = time.strptime("2026-12-10 18:20", "%Y-%m-%d %H:%M")
    name = naming.run_name("real-align", when)
    assert name == "20261210-6pm-real-align" and naming.parse_run(name) == ("real-align", "2026-12-10")
    assert naming.parse_run(name + "_b") == ("real-align", "2026-12-10")
    assert naming.parse_run("Run_old_2026-11-25_8pm") == ("old", "2026-11-25")         # made with the defaults
    home = paths.Home(tmp_path)
    assert home / name == tmp_path / "10.12.2026" / name
    old = tmp_path / "2026-Nov-25" / "Run_old_2026-11-25_8pm"
    old.mkdir(parents=True)
    (tmp_path / "10.12.2026" / name).mkdir(parents=True)
    assert [p.name for p in home.iterdir()] == ["20261210-6pm-real-align", "Run_old_2026-11-25_8pm"]
    monkeypatch.setenv("SFSC_RUN_FOLDER", "{label}@{yyyy}-{Mon}-{dd}")
    assert naming.run_name("x", when) == "x@2026-Dec-10" and naming.parse_run("x@2026-Dec-10_c") == ("x", "2026-12-10")


@pytest.mark.parametrize("kind,bad", [
    ("run_folder", "Run_{yyyy}-{mm}-{dd}"),                 # no label
    ("run_folder", "Run_{label}_{yyyy}"),                   # no full date
    ("run_folder", "Run/{label}_{yyyy}-{mm}-{dd}"),         # not one folder
    ("run_folder", "Run_{label}_{yyyy}-{mm}-{dd}_{hour:>4}"),   # a format spec
    ("day_folder", "{yyyy}-{mm}"),
    ("day_folder", "{yyyy}-{mm}-{dd}-{label}"),             # label is not a day field
    ("arm_folder", "{unit}/{method}"),                      # two halves would share a folder
    ("arm_folder", "../{unit}/{half}/{method}"),
    ("arm_folder", "/{unit}/{half}/{method}"),
    ("arm_folder", "{unit}//{half}/{method}"),
])
def test_bad_patterns_are_refused(kind, bad, monkeypatch):
    monkeypatch.setenv("SFSC_" + kind.upper(), bad)
    with pytest.raises(UserError):
        naming.pattern(kind)


def test_arm_values_are_checked(tmp_path):
    for bad in ("", "a/b", ".."):
        with pytest.raises(UserError):
            naming.arm_dir(tmp_path, bad, "A", "m")


def test_config_written_extended_and_guarded(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["sfsc-real", "--set=ribosome_aligned", "--tag=x", "--gpu-turns"])
    d = naming.arm_dir(tmp_path, "ribosome_aligned", "A", "trans_x")
    rec = naming.write_arm_config(d, "sfsc-real", "ribosome_aligned", "ribosome_aligned", "A", "trans_x")
    assert rec["options"] == {"set": "ribosome_aligned", "tag": "x", "gpu-turns": True}
    assert rec["patterns"] == naming.DEFAULT and rec["resumes"] == []
    naming.write_arm_config(d, "sfsc-real", "ribosome_aligned", "ribosome_aligned", "A", "trans_x", options={"cap": "50"})
    on_disk = json.loads((d / "config.json").read_text())
    assert on_disk["options"]["tag"] == "x" and [r["options"] for r in on_disk["resumes"]] == [{"cap": "50"}]
    with pytest.raises(UserError, match="holds another arm"):
        naming.write_arm_config(d, "sfsc-real", "ribosome_aligned", "ribosome_aligned", "B", "trans_x", options={})
    assert naming.read_arm_config(tmp_path) is None


def test_find_arm_old_layout_custom_pattern_and_scan(tmp_path, monkeypatch):
    old = tmp_path / "c0" / "A" / "eman2"                    # written before config.json existed
    old.mkdir(parents=True)
    assert naming.find_arm(tmp_path, "c0", "A", "eman2") == old
    monkeypatch.setenv("SFSC_ARM_FOLDER", "{method}/{unit}-{half}")
    new = naming.arm_dir(tmp_path, "c0", "B", "trans_fast")
    assert new == tmp_path / "trans_fast" / "c0-B"
    naming.write_arm_config(new, "sfsc-simulated", "cone10", "c0", "B", "trans_fast", options={})
    assert naming.find_arm(tmp_path, "c0", "B", "trans_fast") == new
    assert naming.find_arm(tmp_path, "c0", "A", "eman2") == old                   # old runs still read by name
    monkeypatch.delenv("SFSC_ARM_FOLDER")                                          # the pattern changed back
    assert naming.find_arm(tmp_path, "c0", "B", "trans_fast") == new               # found by its config.json
    assert [d for d, _ in naming.arms(tmp_path, half="B")] == [new]
    with pytest.raises(UserError, match="no arm"):
        naming.find_arm(tmp_path, "c1", "A", "eman2")
    assert naming.find_arm(tmp_path, "c1", "A", "eman2", must_exist=False) == tmp_path / "c1" / "A" / "eman2"


def test_find_arm_checks_the_config_of_the_pattern_folder(tmp_path, monkeypatch):
    """A folder at the pattern's place that holds another arm (its config.json says so) is not taken."""
    monkeypatch.setenv("SFSC_ARM_FOLDER", "{half}/{unit}/{method}")
    other = tmp_path / "c0" / "A" / "m"                                            # the default place of c0/A/m ...
    naming.write_arm_config(other, "p", "s", "A", "c0", "m", options={})          # ... holds arm A/c0/m of this pattern
    monkeypatch.delenv("SFSC_ARM_FOLDER")
    with pytest.raises(UserError, match="no arm"):
        naming.find_arm(tmp_path, "c0", "A", "m")


def test_arm_files_joins_configured_and_old_arms(tmp_path, monkeypatch):
    (tmp_path / "c0" / "A" / "eman2").mkdir(parents=True)
    (tmp_path / "c0" / "A" / "eman2" / "record.json").write_text("{}")
    monkeypatch.setenv("SFSC_ARM_FOLDER", "{method}/{unit}/{half}")
    d = naming.arm_dir(tmp_path, "c1", "B", "trans_fast")
    naming.write_arm_config(d, "p", "s", "c1", "B", "trans_fast", options={})
    (d / "record.json").write_text("{}")
    assert naming.arm_files(tmp_path, "record.json", legacy_glob="c*/*/*/record.json") == sorted(
        [tmp_path / "c0" / "A" / "eman2" / "record.json", d / "record.json"])
