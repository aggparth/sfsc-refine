"""RELION's programs without a shell (relion.runner.RelionRunner, phase 3 step 5), with fake relion_reconstruct,
relion_mask_create and relion_postprocess (setting relion_bin) that record their arguments and write small outputs: the starting
K (kratchet.gold_k0) and a Dynamic K check (KRatchet._gold_compute) give RELION the same arguments as the shell commands used
until 11 Dec 2026 (written out below as they were), each program's output in its own log; a failure names the command and
shows the end of its log; a missing program says so; MPI only when set. The registration and the pair's K are stubbed (no
real maps)."""
import json
import os
import sys

import numpy as np
import pytest

from sfsc_refine.fsc import averages as rsc
from sfsc_refine.k_selection import kratchet as krm
from sfsc_refine.relion import runner as rr
from sfsc_refine.relion import score as rs
from sfsc_refine.utils.errors import CommandFailed

N, PX = 60, 4.0                                     # RELION's box and pixel size of the fake set

FAKE = r'''#!{python}
import json, os, sys
import numpy as np
prog = os.path.basename(sys.argv[0])
a = sys.argv[1:]
with open(os.environ["FAKE_RELION_RECORD"], "a") as f:
    f.write(json.dumps(dict(prog=prog, args=a, cwd=os.getcwd())) + "\n")
print(prog, "running")
if os.environ.get("FAKE_RELION_FAIL") == prog:
    print("ERROR: something went wrong in", prog)
    sys.exit(3)
out = a[a.index("--o") + 1]
if prog == "relion_postprocess":
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    rows = "".join(f"{{j}} {{0.9 if j < 8 else 0.0}}\n" for j in range(31))
    open(out + ".star", "w").write("\ndata_fsc\n\nloop_\n_rlnSpectralIndex #1\n_rlnFourierShellCorrelationCorrected #2\n" + rows)
else:
    import mrcfile
    with mrcfile.new(out, overwrite=True) as m:
        m.set_data(np.zeros(({box}, {box}, {box}), dtype=np.float32))
'''


@pytest.fixture
def fake_relion(tmp_path, monkeypatch):
    b = tmp_path / "relion_bin"
    b.mkdir()
    for prog in ("relion_reconstruct", "relion_mask_create", "relion_postprocess"):
        f = b / prog
        f.write_text(FAKE.format(python=sys.executable, box=N))
        f.chmod(0o755)
    rec = tmp_path / "record.jsonl"
    monkeypatch.setenv("SFSC_RELION_BIN", str(b))
    monkeypatch.setenv("FAKE_RELION_RECORD", str(rec))
    monkeypatch.delenv("SFSC_RELION_MPI", raising=False)
    monkeypatch.setattr(rsc, "register", lambda MA, MB, K: dict(H=np.eye(3).tolist(), s=[0.0, 0.0, 0.0], corr=1.0, H_deg=0.0))
    monkeypatch.setattr(rs, "k_of_pair", lambda MA, MB: 7)

    def calls():
        return [json.loads(x) for x in rec.read_text().splitlines()] if rec.exists() else []
    return calls


def relion_work(tmp_path, n=6):
    rw = tmp_path / "relion_work"
    rw.mkdir(exist_ok=True)
    rows = "".join(f"parts/p{i:03d}.mrc wedge.mrc 1\n" for i in range(n))
    (rw / "particles.star").write_text(
        "\ndata_optics\n\nloop_\n_rlnOpticsGroup #1\n_rlnImagePixelSize #2\n_rlnImageSize #3\n_rlnImageDimensionality #4\n"
        f"1 {PX} {N} 3\n\ndata_particles\n\nloop_\n_rlnImageName #1\n_rlnCtfImage #2\n_rlnOpticsGroup #3\n" + rows)
    return rw


def halves():
    rng = np.random.default_rng(1)
    A = dict(idx=np.array([0, 2, 4]), R=np.tile(np.eye(3), (3, 1, 1)), tau=rng.standard_normal((3, 3)))
    B = dict(idx=np.array([1, 3, 5]), R=np.tile(np.eye(3), (3, 1, 1)), tau=rng.standard_normal((3, 3)))
    return A, B


def old(cmd):
    """An argument list of the shell command used until 11 Dec 2026 (without its '> x.log 2>&1')."""
    return cmd.split()


def test_starting_k_gives_relion_the_same_arguments(tmp_path, fake_relion):
    A, B = halves()
    work = tmp_path / "k0work"
    K0, j, f, extra = krm.gold_k0(tmp_path / "k0.json", work, A, B, relion_work(tmp_path), None, N + 1, log=lambda m: None)
    got = sorted((c["prog"], c["args"]) for c in fake_relion())
    want = sorted([
        ("relion_reconstruct", old(f"--i A.star --o A.mrc --3d_rot --ctf --angpix {PX}")),
        ("relion_reconstruct", old(f"--i B.star --o B.mrc --3d_rot --ctf --angpix {PX}")),
        ("relion_reconstruct", old(f"--i Bm.star --o Bm.mrc --3d_rot --ctf --angpix {PX}")),
        ("relion_mask_create", old(f"--denovo --box_size {N} --outer_radius {0.40 * N:.2f} --width_soft_edge {0.08 * N:.2f} "
                                   f"--angpix {PX} --o sphere.mrc")),
        ("relion_postprocess", old(f"--i A.mrc --i2 Bm.mrc --mask sphere.mrc --force_mask --angpix {PX} --o pp/postprocess")),
    ])
    assert got == want
    assert all(c["cwd"] == str(work) for c in fake_relion())
    for lg in ("A.log", "B.log", "Bm.log", "mask.log", "pp.log"):          # each program's output in its own log
        assert "running" in (work / lg).read_text()
    assert not list(work.glob("*.mrc")) and not list((work / "pp").glob("*.mrc"))   # the maps are deleted
    assert K0 == krm.k_from_fsc(j, f, N + 1, N)[0] and extra["register_B_onto_A"]["K"] == 7
    stars = (work / "A.star").read_text()
    assert str(tmp_path / "relion_work" / "parts" / "p000.mrc") in stars            # RELION's own particle files


def test_a_dynamic_k_check_gives_relion_the_same_arguments(tmp_path, fake_relion):
    work = tmp_path / "krA"
    kr = krm.KRatchet(work, 5, np.array([0, 2, 4]), relion_work(tmp_path), None, "A", tmp_path / "sync", N + 1, log=lambda m: None)
    first = fake_relion()
    assert [(c["prog"], c["args"]) for c in first] == [("relion_mask_create", old(
        f"--denovo --box_size {N} --outer_radius {0.40 * N:.2f} --width_soft_edge {0.08 * N:.2f} --angpix {PX} --o sphere.mrc"))]
    A, B = halves()
    d = work / "check0001"
    d.mkdir()
    j, f, extra = kr._gold_compute(A, B, d)
    got = sorted((c["prog"], c["args"]) for c in fake_relion()[1:])
    want = sorted([
        ("relion_reconstruct", old(f"--i A.star --o A.mrc --3d_rot --ctf --angpix {PX}")),
        ("relion_reconstruct", old(f"--i B.star --o B.mrc --3d_rot --ctf --angpix {PX}")),
        ("relion_reconstruct", old(f"--i Bm.star --o Bm.mrc --3d_rot --ctf --angpix {PX}")),
        ("relion_postprocess", old(f"--i A.mrc --i2 Bm.mrc --mask {kr.sphere} --force_mask --angpix {PX} --o pp/postprocess")),
    ])
    assert got == want
    assert extra["register_B_onto_A"]["K"] == 7 and kr.H_reg == np.eye(3).tolist()
    assert not list(d.glob("*.mrc")) and kr.sphere.exists()                         # the check's maps deleted, the sphere kept


def test_a_failure_names_the_command_and_shows_its_log(tmp_path, fake_relion, monkeypatch):
    monkeypatch.setenv("FAKE_RELION_FAIL", "relion_postprocess")
    A, B = halves()
    with pytest.raises(CommandFailed) as e:
        krm.gold_k0(tmp_path / "k0.json", tmp_path / "w", A, B, relion_work(tmp_path), None, N + 1, log=lambda m: None)
    msg = str(e.value)
    assert "exit 3" in msg and "relion_postprocess --i A.mrc --i2 Bm.mrc" in msg
    assert "last lines of pp.log" in msg and "ERROR: something went wrong in relion_postprocess" in msg


def test_a_missing_program(tmp_path, monkeypatch):
    monkeypatch.setenv("SFSC_RELION_BIN", str(tmp_path / "empty"))
    (tmp_path / "w").mkdir()
    r = rr.RelionRunner()
    with pytest.raises(CommandFailed, match="RELION program not found.*relion_reconstruct.*setting relion_bin"):
        r.reconstruct("A", PX, tmp_path / "w")


def test_mpi_only_when_set(monkeypatch):
    monkeypatch.delenv("SFSC_RELION_BIN", raising=False)
    monkeypatch.delenv("SFSC_RELION_MPI", raising=False)
    assert rr.RelionRunner().reconstruct_args("A.star", "A.mrc", PX)[:2] == ["relion_reconstruct", "--i"]
    monkeypatch.setenv("SFSC_RELION_MPI", "1")
    assert rr.RelionRunner().reconstruct_args("A.star", "A.mrc", PX)[0] == "relion_reconstruct"
    monkeypatch.setenv("SFSC_RELION_MPI", "3")
    assert rr.RelionRunner().reconstruct_args("A.star", "A.mrc", PX)[:5] == ["mpirun", "-n", "3", "relion_reconstruct_mpi", "--i"]


def test_no_shell_left_in_kratchet():
    src = open(krm.__file__).read()
    assert "shell=True" not in src and "2>&1" not in src
    assert os.path.basename(rr.__file__) == "runner.py"
