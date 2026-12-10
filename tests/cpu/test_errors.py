"""utils.errors: user errors stop a program with one line; every console program is wrapped; option checks are not asserts."""
import ast
import os
import subprocess
import sys

import pytest

from sfsc_refine import config
from sfsc_refine.utils.errors import CommandFailed, UserError, program

try:
    import tomllib
except ModuleNotFoundError:                                      # Python < 3.11
    import tomli as tomllib

with open(config.REPO_ROOT / "pyproject.toml", "rb") as _f:
    SCRIPTS = tomllib.load(_f)["project"]["scripts"]


def test_program_turns_a_user_error_into_one_line(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["/env/bin/sfsc-example", "--x=1"])

    @program
    def main():
        raise UserError("--x=1: only 2")
    with pytest.raises(SystemExit) as e:
        main()
    assert str(e.value) == "sfsc-example: --x=1: only 2" and e.value.__cause__ is None and e.value.__suppress_context__
    assert main.sfsc_program and main.__name__ == "main"


def test_program_passes_other_errors_and_results(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["-c"])

    @program
    def fails():
        raise CommandFailed("relion_reconstruct failed (1): log x.log")

    @program
    def ok(a, b=2):
        return a + b
    with pytest.raises(CommandFailed):
        fails()
    assert ok(1, b=3) == 4
    assert issubclass(UserError, Exception) and not issubclass(UserError, SystemExit)   # the External job's handler sees it
    assert issubclass(CommandFailed, RuntimeError)


def test_program_name_falls_back_to_the_module(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["/x/sfsc_refine/pipelines/real_data.py"])

    @program
    def main():
        raise UserError("bad")
    with pytest.raises(SystemExit) as e:
        main()
    assert str(e.value) == f"{__name__}: bad"


def _tree(module):
    return ast.parse((config.PACKAGE_ROOT / (module.replace("sfsc_refine.", "").replace(".", "/") + ".py")).read_text())


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_every_program_is_wrapped(name):
    mod, func = SCRIPTS[name].split(":")
    defs = [n for n in _tree(mod).body if isinstance(n, ast.FunctionDef) and n.name == func]
    assert len(defs) == 1
    assert any(isinstance(d, ast.Name) and d.id == "program" for d in defs[0].decorator_list), \
        f"{name}: {mod}.{func} is not wrapped with @program (utils.errors)"


def _strings(node):
    """The literal text of a message expression (plain and f-strings)."""
    return " ".join(n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str))


def test_option_checks_are_not_asserts():
    """An assert disappears under `python -O`; a check whose message names an option must raise UserError."""
    bad = []
    for p in sorted(config.PACKAGE_ROOT.rglob("*.py")):
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.Assert) and n.msg is not None and "--" in _strings(n.msg):
                bad.append(f"{p.relative_to(config.PACKAGE_ROOT)}:{n.lineno}")
    assert not bad, bad


def test_a_real_program_stops_with_one_line(tmp_path):
    """sfsc-prep-ribosome-flip refuses to overwrite its output folder: one line, status 1, no traceback, nothing written."""
    dst = tmp_path / "exists"
    dst.mkdir()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", MPLBACKEND="Agg", SFSC_CONFIG=str(tmp_path / "missing.ini"),
               SFSC_DATA=str(tmp_path), PYTHONPATH=str(config.PACKAGE_ROOT.parent))
    code = ("import sys; sys.argv = ['sfsc-prep-ribosome-flip', '--signs=RUN', '--dst=" + str(dst) + "']; "
            "from sfsc_refine.data_prep import ribosome_flip as m; m.main()")
    p = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 1, p.stderr[-1500:]
    assert "Traceback" not in p.stderr
    assert p.stderr.strip().splitlines()[-1] == f"sfsc-prep-ribosome-flip: {dst} exists: not overwritten"
    assert sorted(x.name for x in tmp_path.iterdir()) == ["exists"] and not list(dst.iterdir())



def test_external_job_reports_a_user_error_to_relion(tmp_path):
    """A misspelt label: RELION_JOB_EXIT_FAILURE, status 1, and run.err holds the message (no traceback)."""
    out = tmp_path / "External" / "job001"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", MPLBACKEND="Agg", SFSC_CONFIG=str(tmp_path / "missing.ini"),
               PYTHONPATH=str(config.PACKAGE_ROOT.parent))
    code = ("import sys; sys.argv = ['sfsc-relion-external', '--o', " + repr(str(out)) + ", '--gpu_turn', '1']; "
            "from sfsc_refine.relion import external_job as m; m.main()")
    p = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 1, p.stderr[-1500:]
    assert (out / "RELION_JOB_EXIT_FAILURE").exists() and not (out / "RELION_JOB_EXIT_SUCCESS").exists()
    err = (out / "run.err").read_text()
    assert err.startswith("error: unknown label --gpu_turn (did you mean --gpu_turns?)") and "Traceback" not in err
