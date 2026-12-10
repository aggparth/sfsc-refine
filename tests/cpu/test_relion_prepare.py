"""relion.prepare on a tiny fake set (pipelines.real_baselines.frame replaced): RELION's command goes to command.txt and nothing
else in the process is touched. Until 11 Dec 2026 it replaced subprocess.run for the whole process, so the git calls of
utils.provenance failed quietly (RELION arm config.json with commit null) and a command.txt with a git command was written into
the package folder (S-210)."""
import json
import subprocess
import sys

import numpy as np

from sfsc_refine import config
from sfsc_refine.pipelines import real_baselines as rb
from sfsc_refine.relion import baseline as ral
from sfsc_refine.relion import prepare
from sfsc_refine.utils import paths, provenance

N = 8


def fake_frame(name, data_root=None):
    rng = np.random.default_rng(0)
    F = rng.standard_normal((6, N, N, N)).astype(np.float32)
    Q = np.tile(np.eye(3), (6, 1, 1))
    return F, Q, None, np.ones((N, N, N), dtype=np.float32), 4.0, {}, N


def test_prepare_writes_the_command_and_touches_nothing_else(tmp_path, monkeypatch):
    monkeypatch.setattr(rb, "frame", fake_frame)
    monkeypatch.setattr(provenance, "require_clean_tree", lambda allowed: None)
    monkeypatch.setattr(ral, "N", ral.N)                       # run_relion sets the module's box and pixel size; put them back
    monkeypatch.setattr(ral, "APIX", ral.APIX)
    run_before = subprocess.run
    stray = config.REPO_ROOT / "command.txt"
    stray_before = stray.exists()
    monkeypatch.setattr(paths, "RESULTS_HOME", paths.Home(tmp_path))      # --resume names a run under the results folder
    name = "Run_prepare-test_2026-12-11_2am"
    run = paths.RESULTS_HOME / name
    monkeypatch.setattr(sys, "argv", ["sfsc-relion-prepare", f"--resume={name}", "--set=fake", "--mpi=1", "--threads=2"])
    prepare.main()
    w = run / "fake" / "relion_work"
    cmd = (w / "command.txt").read_text()
    assert cmd.startswith("relion_refine --i particles.star --ref ref.mrc --o run/run --j 2")
    assert "particles.star" in (w / "SHA256SUMS").read_text()
    assert subprocess.run is run_before                        # the process's subprocess.run is untouched
    assert stray.exists() == stray_before                       # no command.txt left in the package folder
    for h in "AB":
        rec = json.loads((run / "fake" / h / "relion" / "config.json").read_text())
        assert rec["commit"] is not None, rec                  # the git calls worked: the commit is recorded
