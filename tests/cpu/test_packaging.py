"""Packaging: every console script in pyproject.toml points at a function that exists, and the RELION shell scripts that
ship with the package are valid bash and executable."""
import importlib
import os
import shutil
import subprocess

import pytest

from sfsc_refine import config

try:
    import tomllib
except ImportError:                       # Python 3.10: the same parser, as the tomli package
    tomllib = pytest.importorskip("tomli")


def _scripts():
    with open(config.REPO_ROOT / "pyproject.toml", "rb") as f:
        return tomllib.load(f)["project"]["scripts"]


def test_console_scripts_resolve():
    scripts = _scripts()
    assert len(scripts) >= 20
    for name, target in scripts.items():
        mod, func = target.split(":")
        assert callable(getattr(importlib.import_module(mod), func)), name


SCRIPTS = sorted((config.PACKAGE_ROOT / "relion" / "scripts").glob("*.sh"))


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
@pytest.mark.parametrize("sh", SCRIPTS, ids=[p.name for p in SCRIPTS])
def test_shell_scripts(sh):
    assert subprocess.run(["bash", "-n", str(sh)]).returncode == 0
    assert os.access(sh, os.X_OK)
