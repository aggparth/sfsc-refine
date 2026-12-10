"""Machine-specific settings (sfsc_refine.config): defaults, the INI file, environment overrides, and the files that
provenance records hash."""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from sfsc_refine import config


@pytest.fixture
def clean(monkeypatch, tmp_path):
    """No SFSC_* variables, and an INI file under tmp_path (empty until a test writes it)."""
    for k in list(os.environ):
        if k.startswith("SFSC_"):
            monkeypatch.delenv(k)
    f = tmp_path / "paths.ini"
    monkeypatch.setenv("SFSC_CONFIG", str(f))
    return f


def test_defaults(clean):
    assert config.get("data") == str(config.REPO_ROOT / "DATA")
    assert config.get("results") == str(config.REPO_ROOT / "results")
    assert config.get("relion_env") == "/dev/null"
    for name in ("eman2_bin", "pytom_bin", "relion5py_bin", "relion_host", "chlamy_project", "chlamy_relion_run"):
        assert config.get(name) is None, name


def test_file_then_environment(clean, monkeypatch, tmp_path):
    clean.write_text("[sfsc]\ndata = /srv/data\nresults = out/results\neman2_bin = ~/eman2/bin\n"
                     "relion_env = ~/relion_env.sh\nrelion_host =\n")
    assert config.get("data") == "/srv/data"
    assert config.get("results") == str(config.REPO_ROOT / "out" / "results")          # relative: to the repository
    assert config.get("eman2_bin") == os.path.expanduser("~/eman2/bin")                # local path: ~ expanded
    assert config.get("relion_env") == "~/relion_env.sh"                               # RELION machine: as given
    assert config.get("relion_host") is None                                           # empty: the default
    monkeypatch.setenv("SFSC_DATA", str(tmp_path / "d"))
    assert config.get("data") == str(tmp_path / "d")                                   # the environment wins


def test_require_names_the_missing_setting(clean):
    with pytest.raises(SystemExit, match="eman2_bin.*SFSC_EMAN2_BIN"):
        config.require("eman2_bin")
    assert config.require("data") == str(config.REPO_ROOT / "DATA")


def test_unknown_setting_refused(clean):
    clean.write_text("[sfsc]\neman_bin = /x\n")
    with pytest.raises(SystemExit, match="unknown setting"):
        config.get("data")
    with pytest.raises(KeyError):
        config.get("no_such_setting")


def test_example_file_lists_every_setting():
    import configparser
    p = configparser.ConfigParser(interpolation=None)
    p.read(config.REPO_ROOT / "config" / "paths.example.ini")
    assert sorted(p["sfsc"]) == sorted(config.NAMES)


def test_relion_env_line(clean):
    from sfsc_refine.pipelines.chlamy import relion_steps
    clean.write_text("[sfsc]\nrelion_env = ~/relion/env.sh\n")
    assert relion_steps.relion_env_line() == 'export SFSC_RELION_ENV="$HOME/relion/env.sh"\n'


def _provenance_file_names():
    """Every file name given to write_provenance, and the fingerprint lists."""
    from sfsc_refine.objective import shell_sfsc
    from sfsc_refine.utils import run_folder
    names = set(shell_sfsc.CHECK_FILES) | set(run_folder.NUMERICS_FILES)
    for p in config.PACKAGE_ROOT.rglob("*.py"):
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "write_provenance" and len(n.args) > 1:
                names |= {e.value for e in getattr(n.args[1], "elts", []) if isinstance(e, ast.Constant)}
    return names


def test_provenance_files_exist():
    names = _provenance_file_names()
    assert len(names) > 10
    missing = sorted(n for n in names if not (config.PACKAGE_ROOT / n).is_file())
    assert not missing, missing


def test_fingerprints_compute():
    from sfsc_refine.objective import shell_sfsc
    from sfsc_refine.utils import run_folder
    assert len(run_folder.code_fingerprint()) == 16
    assert len(shell_sfsc.checks_fingerprint(["pipelines/simulated.py"])) == 16
    assert config.package_file(shell_sfsc.__file__) == "objective/shell_sfsc.py"


def test_real_data_sets_follow_the_data_setting(tmp_path):
    """The real-data sets (pipelines.real_data.SETS, also read by real_baselines, relion.prepare and relion.score) are folders of
    the data setting. Version 9878894 looked for them in src/sfsc_refine/pipelines/DATA. A fresh interpreter, because SETS is
    built at import."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("SFSC_")}
    env.update(SFSC_DATA=str(tmp_path / "d"), SFSC_CONFIG=str(tmp_path / "none.ini"),
               PYTHONPATH=os.pathsep.join([str(config.REPO_ROOT / "src")] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])))
    code = "import json; from sfsc_refine.pipelines import real_data as r; print(json.dumps(r.SETS))"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    sets = json.loads(out.strip().splitlines()[-1])
    assert len(sets) > 10
    wrong = {k: v for k, v in sets.items() if os.path.dirname(v) != str(tmp_path / "d")}
    assert not wrong, wrong


class _Stop(Exception):
    pass


def test_baselines_take_the_data_folder(monkeypatch):
    """--data reaches the loader in the baselines (it was read only by pipelines.real_data)."""
    from sfsc_refine.pipelines import real_data as ra
    from sfsc_refine.pipelines import real_baselines as rb
    seen = []

    def fake_load(name, data_root=None):
        seen.append(data_root)
        raise _Stop

    monkeypatch.setattr(ra, "load", fake_load)
    with pytest.raises(_Stop):
        rb.frame("ribosome_unaligned", "/some/data")
    assert seen == ["/some/data"]
    assert ra.set_dir("ribosome_unaligned", "/d") == os.path.join("/d", os.path.basename(ra.SETS["ribosome_unaligned"]))
    assert ra.set_dir("ribosome_unaligned") == ra.SETS["ribosome_unaligned"]


def test_sphere_caches_follow_the_box():
    """k_selection.cutoff and fsc.register keep one soft sphere per box size (they kept the first box's for the process)."""
    from sfsc_refine.fsc import halfmap as hs
    from sfsc_refine.fsc import register as mt
    a, b = mt.sph(9), mt.sph(11)
    assert a.shape == (9, 9, 9) and b.shape == (11, 11, 11)
    assert mt.sph(9) is a and (mt.sph(11) == hs.soft_sphere(11)).all()


def test_resource_settings_and_the_old_environment_name(monkeypatch, capsys):
    from sfsc_refine import config
    for k in ("SFSC_STREAM_CACHE_GB", "SFSC_NJOBS", "SFSC_RELION_SCORE_LOCAL", "RELION_SCORE_LOCAL", "SFSC_CONFIG"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SFSC_CONFIG", "/nonexistent/paths.ini")
    assert (config.get("stream_cache_gb"), config.get("njobs"), config.get("relion_score_local")) == ("0", None, "0")
    monkeypatch.setenv("SFSC_STREAM_CACHE_GB", "12.5")
    monkeypatch.setenv("SFSC_NJOBS", "6")
    assert config.get("stream_cache_gb") == "12.5"
    from sfsc_refine.objective import shell_sfsc as oc
    assert oc.pool_size(32) == 6
    monkeypatch.setenv("RELION_SCORE_LOCAL", "1")                  # the earlier name, still read
    assert config.get("relion_score_local") == "1"
    assert "RELION_SCORE_LOCAL is read as SFSC_RELION_SCORE_LOCAL" in capsys.readouterr().err
    monkeypatch.setenv("SFSC_RELION_SCORE_LOCAL", "0")             # the new name wins
    assert config.get("relion_score_local") == "0"
