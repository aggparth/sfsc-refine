"""Restarts are the default since 12 Dec 2026 (pipelines.real_data.restarts_of; --no-restart-best: the run of before) and an
unfinished half keeps the restart setting it started with (optimise.passes.restart_setting)."""
import json

import numpy as np
import pytest

from sfsc_refine.optimise import passes as tp
from sfsc_refine.pipelines import real_data as rd
from sfsc_refine.pipelines import simulated as sim
from sfsc_refine.utils.errors import UserError


def test_on_by_default_off_with_the_option(capsys):
    assert rd.restarts_of(["--tag=t"], 5) is True
    assert rd.restarts_of(["--no-restart-best"], 5) is False
    assert rd.restarts_of(["--restart-best"], 5) is True and "is the default" in capsys.readouterr().err
    assert rd.restarts_of([], 0) is False and "need the Dynamic K checks" in capsys.readouterr().err
    with pytest.raises(UserError, match="needs --dynamic-k-every > 0"):
        rd.restarts_of(["--restart-best"], 0)
    with pytest.raises(UserError, match="give one"):
        rd.restarts_of(["--restart-best", "--no-restart-best"], 5)
    for opts in (rd.OPTIONS, sim.OPTIONS):
        assert opts.problems(["--no-restart-best"]) == [] and opts.problems(["--restart-best"]) == []


def test_a_new_half_records_its_setting(tmp_path):
    d = tmp_path / "A" / "sfsc_t"
    tp.restart_setting(d, True)
    assert json.load(open(d / "restart_setting.json")) == {"restart_best": True}
    tp.restart_setting(d, True)                                   # the same setting again: fine
    with pytest.raises(UserError, match="started with restarts; resume it with --restart-best"):
        tp.restart_setting(d, False)


def test_a_half_begun_before_the_record_keeps_its_setting(tmp_path):
    d = tmp_path / "B" / "sfsc_old"
    d.mkdir(parents=True)
    np.savez(d / "passes_ckpt.npz", x=np.zeros(1))                # an unfinished half of the code before 12 Dec
    (d / "provenance.json").write_text(json.dumps(dict(command="python -m sfsc_refine.pipelines.real_data --tag=old")))
    with pytest.raises(UserError, match="started without restarts; resume it with --no-restart-best"):
        tp.restart_setting(d, True)
    tp.restart_setting(d, False)                                  # resumed as it started: recorded
    assert json.load(open(d / "restart_setting.json")) == {"restart_best": False}
    e = tmp_path / "B" / "sfsc_oldrb"
    (e / "pass1").mkdir(parents=True)
    np.savez(e / "pass1" / "ckpt.npz", x=np.zeros(1))
    (e / "provenance.json").write_text(json.dumps(dict(command="python -m sfsc_refine.pipelines.real_data --tag=oldrb --restart-best")))
    tp.restart_setting(e, True)                                   # began with --restart-best: the default now, fine
