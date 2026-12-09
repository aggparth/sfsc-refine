"""Every console program answers --help: it prints its module's description, exits with status 0, and writes nothing.

Without this check several programs started their work when given --help (a data preparation, a RELION baseline), since
their arguments are read as key=value pairs and unknown flags are ignored. Each program runs in its own process, in an empty
temporary folder, with the GPU hidden and the settings file pointed at a missing file."""
import os
import subprocess
import sys

import pytest

from sfsc_refine import config

try:
    import tomllib
except ImportError:                       # Python 3.10: the same parser, as the tomli package
    tomllib = pytest.importorskip("tomli")

with open(config.REPO_ROOT / "pyproject.toml", "rb") as _f:
    SCRIPTS = tomllib.load(_f)["project"]["scripts"]


def _status():
    return subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=config.REPO_ROOT,
                          capture_output=True, text=True).stdout


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_help(name, tmp_path):
    mod, func = SCRIPTS[name].split(":")
    before = _status()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", MPLBACKEND="Agg", SFSC_CONFIG=str(tmp_path / "missing.ini"),
               PYTHONPATH=str(config.PACKAGE_ROOT.parent))
    code = f"import sys; sys.argv = [{name!r}, '--help']; import {mod} as m; m.{func}()"
    p = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-1500:]
    assert len(p.stdout.strip()) > 40, p.stdout
    assert not list(tmp_path.iterdir()), "files written in the working folder"
    assert _status() == before, "the repository changed"
