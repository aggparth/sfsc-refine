"""The global search's round-by-round path and its options (CPU; the GPU array library replaced by numpy inside the test only):
the within-half cut of the weights is optional; the fixed mode through search_dk (K set by hand, no K update) gives exactly the poses
of the per-half path (search_half with the whole schedule); the poses of every round are kept; the hand-over points of a schedule;
the removed options stop the program with a message."""
import sys
import types

import numpy as np
import pytest

from sfsc_refine.pipelines import global_search as gs


def numpy_as_cupy(monkeypatch):
    """A numpy stand-in for cupy / cupyx.scipy.ndimage, for this test only (monkeypatch restores sys.modules)."""
    import scipy.ndimage
    cp = types.ModuleType("cupy")
    for k in dir(np):
        if not k.startswith("__"):
            setattr(cp, k, getattr(np, k))
    for k in ("abs", "sum", "max", "min", "round", "any", "all"):
        setattr(cp, k, getattr(np, k))
    cp.asnumpy = np.asarray
    cp.get_default_memory_pool = lambda: types.SimpleNamespace(free_all_blocks=lambda: None)
    cx, cxs, nd = types.ModuleType("cupyx"), types.ModuleType("cupyx.scipy"), types.ModuleType("cupyx.scipy.ndimage")
    nd.affine_transform = scipy.ndimage.affine_transform
    cx.scipy, cxs.ndimage = cxs, nd
    for name, mod in (("cupy", cp), ("cupyx", cx), ("cupyx.scipy", cxs), ("cupyx.scipy.ndimage", nd)):
        monkeypatch.setitem(sys.modules, name, mod)


def test_weights_cut_is_optional():
    F = np.array([1, .9, .8, .7, .1, .3, .2, .05, .3])
    assert gs.shell_weights(F, 8).tolist() == gs.shell_weights(F, 8, cut=True).tolist() == [0, 1, 1, 1, 0, 0, 0, 0, 0]
    np.testing.assert_allclose(gs.shell_weights(F, 8, cut=False), [0, 1, 1, 1, .2 / 1.1, .6 / 1.3, .4 / 1.2, .1 / 1.05, .6 / 1.3])
    assert gs.shell_weights(F, 5, cut=False)[6:].tolist() == [0, 0, 0]


def test_handover_points():
    assert gs.handover_points(gs.SCHEDULE) == [("after15", 6), ("after7p5", 7), ("after3p75", 8)]
    assert gs.handover_points(gs.SCHEDULES["short"]) == [("after15", 1)]


def test_removed_and_new_options():
    assert gs.OPTIONS.parse(["--resume=R", "--set=S", "--fixed-k=8", "--subgroup-cut", "--mode=fixed"]) == \
        {"resume": "R", "set": "S", "fixed-k": "8", "mode": "fixed"}
    with pytest.raises(SystemExit, match="--halves was removed: both halves are searched together"):
        gs.OPTIONS.parse(["--resume=R", "--set=S", "--halves=A"])
    with pytest.raises(SystemExit, match="--K was removed: K is chosen between the halves"):
        gs.OPTIONS.parse(["--resume=R", "--set=S", "--K=8"])


def test_fixed_mode_round_by_round_equals_per_half_path(monkeypatch):
    numpy_as_cupy(monkeypatch)
    small = (("global", 30.0, None), ("local", 15.0, 30.0))
    P, w, Rt, dt = gs.make_synthetic(16, 21, 1.0, 20261211)
    hv = {"A": np.arange(0, 16, 2), "B": np.arange(1, 16, 2)}
    quiet = lambda m: None
    old = {h: gs.search_half(P[i], w, K=6, margin=3, max_shift=4.0, log=quiet, schedule=small)[:2] for h, i in hv.items()}
    kept = []
    R, tau, info = gs.search_dk(P, w, hv, None, schedule=small, max_shift=4.0, log=quiet, fixed_k=6, subgroup_cut=True,
                                keep_rounds=kept)
    for h in hv:
        assert np.array_equal(old[h][0], R[h]) and np.array_equal(old[h][1], tau[h])
    assert len(kept) == 2 and all(np.array_equal(kept[-1][h][0], R[h]) for h in hv)
    assert info["mode"] == "fixed" and info["k_rule"] == "set by hand" and [r["K_used"] for r in info["rounds"]] == [6, 6]
    assert all(r["K_check"] is None for r in info["rounds"])
    assert all("moved_over_1deg_share" in r["halves"][h] for r in info["rounds"] for h in hv)


def test_fixed_mode_keeps_the_first_check(monkeypatch):
    numpy_as_cupy(monkeypatch)
    small = (("global", 30.0, None), ("local", 15.0, 30.0))
    P, w, Rt, dt = gs.make_synthetic(16, 21, 1.0, 20261211)
    hv = {"A": np.arange(0, 16, 2), "B": np.arange(1, 16, 2)}
    calls = []

    def check(rnd, R, tau):
        calls.append(rnd)
        return 5 + rnd, dict(rule="test")
    _, _, fixed = gs.search_dk(P, w, hv, check, schedule=small, max_shift=4.0, log=lambda m: None, k_update=False, subgroup_cut=False)
    assert calls == [0] and [r["K_used"] for r in fixed["rounds"]] == [5, 5] and fixed["k_rule"].startswith("between halves")
    calls.clear()
    _, _, dk = gs.search_dk(P, w, hv, check, schedule=small, max_shift=4.0, log=lambda m: None, subgroup_cut=False)
    assert calls == [0, 1, 2] and [r["K_used"] for r in dk["rounds"]] == [5, 6] and dk["mode"] == "dk"
