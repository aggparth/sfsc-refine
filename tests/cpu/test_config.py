"""Machine-specific settings (sfsc_refine.config): defaults, the INI file, environment overrides, and the files that
provenance records hash."""
import ast
import os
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

