"""Command-line options (sfsc_refine.utils.cli.Options): unknown, misspelt, removed and malformed options stop a program; every
option a program reads is declared in its OPTIONS (read from the source, so a new option cannot be added without declaring it);
the reproduction commands of 10 Dec and the documentation's examples still pass."""
import ast
import importlib
import re
import shlex
from pathlib import Path

import pytest

from sfsc_refine.utils.cli import Options
from sfsc_refine.utils.errors import UserError

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "sfsc_refine"


def scripts():
    """{console script: module} from pyproject.toml."""
    text = (ROOT / "pyproject.toml").read_text()
    return dict(re.findall(r'^(sfsc-[a-z0-9-]+) = "(sfsc_refine[a-z0-9_.]*):main"', text, flags=re.M))


def options_of(module):
    m = importlib.import_module(module)
    return getattr(m, "OPTIONS", None)


def test_options_messages():
    o = Options(values=("halves", "k-update"), flags=("gpu-turns",), removed={"prior": "the pose prior went (10 Dec)"}, prog="x")
    assert o.problems(["--halves=A", "--k-update=5", "--gpu-turns"]) == []
    msgs = [m for _, m in o.problems(["--gpu-turn", "--k-updat=5", "--prior=1", "--halves", "A", "--gpu-turns=1", "--zzz"])]
    assert msgs == ["unknown option --gpu-turn (did you mean --gpu-turns?)", "unknown option --k-updat (did you mean --k-update?)",
                    "--prior was removed: the pose prior went (10 Dec)", "--halves needs a value: --halves=VALUE",
                    "unexpected argument 'A' (options are --name=value or --name)",
                    "--gpu-turns is a switch: give --gpu-turns without a value", "unknown option --zzz"]
    with pytest.raises(SystemExit, match="x: unknown option --gpu-turn .*\nknown options: --gpu-turns --halves=... --k-update=..."):
        o.parse(["--gpu-turn"])
    assert o.parse(["--halves=A,B", "--gpu-turns"]) == {"halves": "A,B"}
    assert Options(positional=1).problems(["export"]) == [] and len(Options(positional=1).problems(["a", "b"])) == 1


def test_every_console_script_declares_its_options():
    missing = [s for s, mod in scripts().items() if s != "sfsc-relion-external" and options_of(mod) is None]
    assert not missing, f"no OPTIONS in {missing}"


DICT_VARS = {"args", "a", "opts"}
NOT_OPTIONS = {"sfsc-relion-score": {"iterations"}}      # a["iterations"] there is a record's field, not an option


def read_names(path):
    """Option names the module's code reads: args.get("x") / args["x"] / "x" in args (args, a, opts), "--x" in sys.argv[...],
    arg("x", ...), a.startswith("--x="), and "--x" members of a set intersected with sys.argv."""
    tree = ast.parse(path.read_text())
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "get" and \
                isinstance(n.func.value, ast.Name) and n.func.value.id in DICT_VARS and n.args and \
                isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
            out.add(n.args[0].value)
        elif isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id in DICT_VARS and \
                isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str):
            out.add(n.slice.value)
        elif isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], (ast.In, ast.NotIn)) and \
                isinstance(n.left, ast.Constant) and isinstance(n.left.value, str):
            right = n.comparators[0]
            if isinstance(right, ast.Name) and right.id in DICT_VARS:
                out.add(n.left.value)
            elif "argv" in ast.unparse(right) and n.left.value.startswith("--"):
                out.add(n.left.value[2:])
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "arg" and n.args and \
                isinstance(n.args[0], ast.Constant):
            out.add(n.args[0].value)
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "startswith" and n.args and \
                isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str) and re.fullmatch(r"--[\w-]+=", n.args[0].value):
            out.add(n.args[0].value[2:-1])
        elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitAnd) and "argv" in ast.unparse(n):
            for side in (n.left, n.right):
                if isinstance(side, ast.Set):
                    out |= {e.value[2:] for e in side.elts if isinstance(e, ast.Constant) and str(e.value).startswith("--")}
    return out


@pytest.mark.parametrize("script, module", sorted((s, m) for s, m in scripts().items() if s != "sfsc-relion-external"))
def test_options_read_are_declared(script, module):
    o = options_of(module)
    read = read_names(SRC.parent / (module.replace(".", "/") + ".py")) - {"=", "help"} - NOT_OPTIONS.get(script, set())
    undeclared = sorted(read - o.values - o.flags - set(o.removed))
    assert not undeclared, f"{script}: reads options not in its OPTIONS (they would be refused): {undeclared}"
    assert o.prog == script


def test_external_job_labels():
    from sfsc_refine.relion import external_job as ej
    read = read_names(SRC / "relion" / "external_job.py") - {"=", "help", "k_saturate"}      # k_saturate: refused (removed)
    assert read <= ej.LABELS, sorted(read - ej.LABELS)
    log = []
    ej.check_labels({"o": "x", "in_parts": "p", "j": "4", "k_update": "5", "pipeline_control": "y"}, log.append)
    assert log == ["[in] label --pipeline_control is not used by this job (ignored)"]
    with pytest.raises(UserError, match="did you mean --gpu_turns"):
        ej.check_labels({"gpu_turn": "1"}, log.append)
    with pytest.raises(UserError, match="k_saturate was removed"):
        ej.check_labels({"k_saturate": "3"}, log.append)


# the package reproduction commands run on 10 Dec (Windows GPU, step 0 and step 1), with their shell variables filled in
REPRODUCTION = [
    "sfsc_refine.pipelines.real_data --resume=Run_real-align_2026-11-04_5pm --set=ribosome_unaligned --data=/w/DATA --code=gpu "
    "--halves=A --tag=globaldk_crab_gpu_pkgcap5 --start-from=stored:global_dk --k-update=5 --k-rule=gold --k-stop=converged --cap=5",
    "sfsc_refine.pipelines.real_data --resume=Run_real-align_2026-11-04_5pm --set=ribosome_unaligned --code=gpu --halves=B "
    "--tag=pkg1 --start-from=stored:global_dk --k-update=5 --k-rule=gold --k-stop=converged --gpu-turns",
    "sfsc_refine.pipelines.simulated --resume=Run_x --dataset=cone10_loc10 --clusters=0 --code=stream --k0=ab "
    "--relion-work=Run_relion-align_2026-10-30_9am --k-update=5 --k-rule=gold --k-stop=converged --start=global_dk "
    "--source=Run_five-cluster-align_2026-11-25_8pm --halves=A --cap=5",
    "sfsc_refine.pipelines.simulated --init --dataset=cone10_loc10",
    "sfsc_refine.pipelines.real_data --init --scratch=/tmp/x",
]


@pytest.mark.parametrize("cmd", REPRODUCTION, ids=lambda c: c.split()[0].split(".")[-1] + " " + c.split()[1])
def test_reproduction_commands_pass(cmd):
    module, *argv = cmd.split()
    assert options_of(module).problems(argv) == []


def doc_commands():
    """Example commands in README.md and docs/*.md: lines starting with an sfsc- script that has no [optional] parts."""
    out = []
    for p in [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md")):
        for line in p.read_text().splitlines():
            s = line.split("#")[0].strip()
            if re.match(r"sfsc-[a-z0-9-]+ ", s) and "[" not in s and not s.endswith("\\"):
                out.append((p.name, s))
    return out


@pytest.mark.parametrize("doc, cmd", doc_commands())
def test_documented_commands_pass(doc, cmd):
    script, *argv = shlex.split(re.sub(r"<[^>]*>", "PLACEHOLDER", cmd))
    module = scripts()[script]
    o = options_of(module)
    if o is None:                     # the External job: RELION's own syntax (--label value)
        return
    assert o.problems(argv) == [], f"{doc}: {cmd}"


def test_the_source_reader_finds_options():
    """read_names finds each way the programs read options (else test_options_read_are_declared would pass on nothing)."""
    assert {"gpu-turns", "restart-best", "allow-dirty", "init", "dynamic-k-every", "tag", "start", "n"} <= \
        read_names(SRC / "pipelines" / "real_data.py")
    assert {"T", "dry", "classes", "refine_iter_max"} <= read_names(SRC / "pipelines" / "chlamy" / "relion_steps.py")
    assert {"fit-run"} <= read_names(SRC / "data_prep" / "groel.py") and {"project"} <= read_names(SRC / "pipelines" / "chlamy" / "prepare.py")
    assert {"gpu_turns", "dynamic_k_every", "in_parts", "o"} <= read_names(SRC / "relion" / "external_job.py")
