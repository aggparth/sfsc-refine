"""Dynamic K (k_selection.kratchet.KRatchet) without RELION: the bookkeeping around a check (K only rises, the objective's
shells follow K, the record, the restart-best snapshots, the checkpoint state and fingerprint) with `measure` replaced by a stub
that returns a given K_new; and the External job's K settings."""
import numpy as np
import pytest

from sfsc_refine.k_selection import kratchet as krm
from sfsc_refine.utils.errors import UserError

N = 60                                            # RELION's box; ours is N + 1


def relion_work(tmp_path, n=6):
    rw = tmp_path / "relion_work"
    rw.mkdir(exist_ok=True)
    rows = "".join(f"parts/p{i}.mrc parts/w{i}.mrc 1\n" for i in range(n))
    (rw / "particles.star").write_text(
        "\ndata_optics\n\nloop_\n_rlnOpticsGroup #1\n_rlnImagePixelSize #2\n_rlnImageSize #3\n_rlnImageDimensionality #4\n"
        f"1 4.0 {N} 3\n\ndata_particles\n\nloop_\n_rlnImageName #1\n_rlnCtfImage #2\n_rlnOpticsGroup #3\n" + rows)
    return rw


def ratchet(tmp_path, every=5, half="A", log=None):
    work = tmp_path / f"kr{half}"
    work.mkdir()
    (work / "sphere.mrc").write_bytes(b"")       # present: no relion_mask_create
    return krm.KRatchet(work, every, np.arange(3), relion_work(tmp_path), None, half, tmp_path / "sync", N + 1,
                        log=log if log is not None else (lambda m: None))


def stub(kr, values):
    """measure() returns the next K_new of `values` and the curve FSC 0.9 up to shell K_new, 0 after it: its first 0.143
    crossing, linear between shells, is K_new + (0.9 - 0.143) / 0.9 RELION shells."""
    it = iter(values)

    def measure(R, tau_total):
        K_new = next(it)
        j = np.arange(N // 2)
        return K_new, K_new, j, np.where(j <= K_new, 0.9, 0.0), dict(computed_by="stub"), 1.0
    kr.measure = measure


class FakeObjective:
    """Stands in for a running objective (objective.gpu / objective.stream Objective): the shells KRatchet.apply sets."""

    def __init__(self, shell_range=(1, 2)):
        self.shell_range = shell_range

    def set_shells(self, K):
        self.shell_range = (1, int(K) + 1)


@pytest.fixture
def shells():
    return FakeObjective()


def test_k_only_rises_and_the_shells_follow(tmp_path, shells):
    kr = ratchet(tmp_path)
    kr.set_initial(10, np.arange(5), np.ones(5), dict(rule="test start"))
    assert (kr.K, kr.seq, len(kr.history)) == (10, 1, 1)
    kr.objective = shells                         # as objective.gpu.run / objective.stream.run do for the pass
    stub(kr, [12, 11, 12, 15])
    R, tau = np.tile(np.eye(3), (3, 1, 1)), np.zeros((3, 3))
    assert kr.check(R, tau) is True and kr.K == 12 and shells.shell_range == (1, 13)
    assert kr.check(R, tau) is False and kr.K == 12 and shells.shell_range == (1, 13)      # K_new 11: K stays
    assert kr.check(R, tau, final=True) is False and kr.K == 12                            # converged at this K
    assert kr.check(R, tau, final=True) is True and kr.K == 15 and shells.shell_range == (1, 16)
    assert [(e["seq"], e["K_new"], e["K"], e.get("final", False)) for e in kr.history] == \
        [(0, 10, 10, False), (1, 12, 12, False), (2, 11, 12, False), (3, 12, 12, True), (4, 15, 15, True)]
    assert all("saturated" not in e for e in kr.history)


def test_a_rise_goes_to_the_objective_that_runs(tmp_path):
    """A rise sets the running objective's shells (Objective.set_shells); with no objective running (between passes) nothing
    is set and the next pass starts at K (until 10 Dec 2026 a rise set objective.gpu's module shells only, so a streamed run
    kept its pass's starting shells)."""
    kr = ratchet(tmp_path)
    kr.set_initial(10, np.arange(5), np.ones(5), dict(rule="test start"))
    running = FakeObjective((1, 11))
    kr.objective = running
    stub(kr, [12, 14])
    R, tau = np.tile(np.eye(3), (3, 1, 1)), np.zeros((3, 3))
    assert kr.check(R, tau) is True and running.shell_range == (1, 13)
    kr.objective = None                           # the pass ended (optimise.passes.run_pass)
    assert kr.check(R, tau) is True and kr.K == 14 and running.shell_range == (1, 13)


def test_run_pass_gives_its_objective_the_pass_settings(tmp_path, monkeypatch):
    """optimise.passes.run_pass with code "stream" and a ratchet: the objective's run gets the caller's settings on the pass's
    shells 1..K (the caller's settings unchanged), a rise inside the pass reaches the objective that the run named, and
    afterwards the ratchet names no objective."""
    import sys
    import types
    from sfsc_refine.objective.settings import RunSettings
    from sfsc_refine.optimise import passes as tp
    seen = {}

    def run(P, mask, R0, outdir, maxIter, log, variant, tau_start, return_tau, ckpt, settings, k_update):   # the objective's run
        obj = FakeObjective(settings.shells)
        k_update.objective = obj                      # as objective.gpu.run / objective.stream.run
        seen.update(start=obj.shell_range, sbatch=settings.sbatch)
        k_update.K = 9                                # as KRatchet.check after a rise
        k_update.apply()
        seen["after_rise"] = obj.shell_range
        return R0, [0.0, 1.0], 1.0, 1, np.zeros((len(R0), 3))
    fake = types.SimpleNamespace(run=run)
    monkeypatch.setitem(sys.modules, "sfsc_refine.objective.stream", fake)
    kr = ratchet(tmp_path)
    kr.K = 7
    given = RunSettings(sbatch=10)
    tp.run_pass(np.zeros((3, 5, 5, 5)), None, np.tile(np.eye(3), (3, 1, 1)), None, tmp_path / "p", 7, 4, {}, "stream",
                log=lambda m: None, k_update=kr, settings=given)
    assert seen == {"start": (1, 8), "sbatch": 10, "after_rise": (1, 10)}
    assert given.shells == (1, 46) and kr.objective is None


def test_due_every_n_and_fixed_k(tmp_path):
    kr = ratchet(tmp_path, every=5)
    assert [k for k in range(16) if kr.due(k)] == [5, 10, 15]
    fixed = ratchet(tmp_path, every=0, half="B")
    assert not any(fixed.due(k) for k in range(30))


def test_fingerprint_keeps_the_earlier_text(tmp_path):
    # the earlier versions wrote f"|kr-{rule}-{every}-{saturate}" + "-converged" with rule gold, saturate 3 for this method
    assert ratchet(tmp_path, every=5).fingerprint == "|kr-gold-5-3-converged"
    assert ratchet(tmp_path, every=0, half="B").fingerprint == "|kr-gold-0-3-converged"


def test_state_round_trip_and_earlier_checkpoints(tmp_path, shells):
    kr = ratchet(tmp_path)
    kr.set_initial(9, np.arange(5), np.ones(5), dict(rule="test start"))
    stub(kr, [13])
    kr.check(np.tile(np.eye(3), (3, 1, 1)), np.zeros((3, 3)))
    st = kr.state()
    assert set(st) == {"K", "seq", "history", "H_reg"}
    other = ratchet(tmp_path, half="B")
    other.objective = shells                      # a run resumed from its checkpoint: the restored K reaches its objective
    other.restore(st)
    assert (other.K, other.seq, len(other.history)) == (13, 2, 2) and shells.shell_range == (1, 14)
    # a checkpoint of the earlier code for the same method (no weights, never saturated) still restores
    other.restore(dict(st, w=None, same=1, saturated=False))
    assert other.K == 13
    # one of a removed variant does not
    with pytest.raises(UserError, match="start that run again"):
        other.restore(dict(st, w=[0.0, 1.0], same=0, saturated=False))
    with pytest.raises(UserError, match="start that run again"):
        other.restore(dict(st, w=None, same=3, saturated=True))


def test_restart_best_keeps_each_check(tmp_path, shells):
    kr = ratchet(tmp_path)
    kr.restart_best = True
    j = np.arange(N // 2)
    kr.set_initial(10, j, np.where(j <= 10, 0.9, 0.0), dict(rule="test start"))
    assert kr.xs[0] == pytest.approx(10 + (0.9 - 0.143) / 0.9)
    stub(kr, [12, 14])
    kr.where = (1, 5)
    kr.check(np.tile(np.eye(3), (3, 1, 1)), np.full((3, 3), 0.5))
    kr.where = (1, 10)
    kr.check(np.tile(np.eye(3), (3, 1, 1)), np.full((3, 3), 0.25))
    assert sorted(kr.snaps) == [1, 2] and set(kr.snaps[1]) == {"R", "tau", "K", "pass_"}
    assert (kr.snaps[1]["K"], kr.snaps[2]["K"], kr.snaps[2]["pass_"]) == (12, 14, 1)
    assert kr.snaps[1]["tau"][0, 0] == 0.5 and kr.xs[2] == pytest.approx(14 + (0.9 - 0.143) / 0.9)


def test_half_names(tmp_path):
    with pytest.raises(ValueError, match="half A or B"):
        ratchet(tmp_path, half="1")


def test_external_job_k_settings():
    from sfsc_refine.relion import external_job as ej
    k = ej.settings({})
    assert (k["k0"], k["every"], k["dynamic"], k["gpu_turns"]) == ("ab", 5, True, None)      # turns: as planned (11 Dec 2026)
    assert ej.settings({"gpu_turns": "0"})["gpu_turns"] is False and ej.settings({"gpu_turns": "1"})["gpu_turns"] is True
    assert ej.settings({"k_update": "0"})["dynamic"] is False
    assert ej.settings({"k_stop": "converged"})["every"] == 5
    for removed in ({"k_stop": "count"}, {"k_saturate": "3"}):
        with pytest.raises(UserError, match="were removed"):
            ej.settings(removed)
