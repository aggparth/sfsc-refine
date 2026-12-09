"""Every module of the package imports (each in its own process, GPU hidden), and no source file is loaded as two modules.

The second check guards a silent failure: several modules keep settings as module globals that other modules change during
a run (e.g. the shell range SHELLS of the objective, changed by the pass driver and by Dynamic K). If one file were loaded
under two names, a change written to one copy would not be seen by the other.

Modules that need an optional extra (pyproject.toml) are checked only when that extra is installed: objective.sfsc_sums needs
torch (extra "torch"), used only by ShellSFSC.evaluate(reference=True), which no pipeline calls."""
import importlib.util
import os
import pkgutil
import subprocess
import sys

import sfsc_refine

SRC = os.path.dirname(os.path.dirname(sfsc_refine.__file__))
OPTIONAL = {"sfsc_refine.objective.sfsc_sums": "torch"}          # module -> the optional package it needs
MODULES = sorted(m.name for m in pkgutil.walk_packages(sfsc_refine.__path__, "sfsc_refine.")
                 if m.name not in OPTIONAL or importlib.util.find_spec(OPTIONAL[m.name]) is not None)


def _env():
    return dict(os.environ, CUDA_VISIBLE_DEVICES="", MPLBACKEND="Agg", PYTHONPATH=SRC)


def test_every_module_imports():
    bad = []
    for name in MODULES:
        p = subprocess.run([sys.executable, "-c", f"import {name}"], env=_env(), capture_output=True, text=True, timeout=300)
        if p.returncode:
            bad.append(f"{name}: {(p.stderr.strip().splitlines() or [''])[-1]}")
    assert not bad, "\n".join(bad)


def test_no_file_loaded_twice():
    code = ("import importlib, sys, os\n"
            f"for n in {MODULES!r}:\n    importlib.import_module(n)\n"
            "seen = {}\n"
            "for k, m in list(sys.modules.items()):\n"
            "    f = getattr(m, '__file__', None)\n"
            "    if f and os.path.realpath(f).startswith(os.path.realpath(" + repr(SRC) + ")):\n"
            "        seen.setdefault(os.path.realpath(f), []).append(k)\n"
            "dup = {f: ks for f, ks in seen.items() if len(ks) > 1}\n"
            "print(dup)\n"
            "sys.exit(1 if dup else 0)\n")
    p = subprocess.run([sys.executable, "-c", code], env=_env(), capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr[-2000:]
