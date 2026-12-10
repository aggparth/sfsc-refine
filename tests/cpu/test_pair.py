"""The two halves as one pair (k_selection.pair.HalfPair), without RELION or a GPU: the heartbeat file, a waiting half stopping
when the other half is gone (killed: its heartbeat gets old; stopped by an error: it says "ended"), a slow but live partner
waited for, a partner that finished, and a resume with the sync folder of an earlier attempt. KRatchet's wait at a check is run
with its RELION computation replaced by a stub."""
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from sfsc_refine.k_selection import kratchet as krm
from sfsc_refine.k_selection import pair as kp

N = 60                                             # RELION's box; ours is N + 1
SHORT = 0.01                                       # partner_timeout_min in these tests: 0.6 s
REAL_SLEEP = time.sleep


def relion_work(tmp_path, n=6):
    rw = tmp_path / "relion_work"
    rw.mkdir(exist_ok=True)
    rows = "".join(f"parts/p{i}.mrc parts/w{i}.mrc 1\n" for i in range(n))
    (rw / "particles.star").write_text(
        "\ndata_optics\n\nloop_\n_rlnOpticsGroup #1\n_rlnImagePixelSize #2\n_rlnImageSize #3\n_rlnImageDimensionality #4\n"
        f"1 4.0 {N} 3\n\ndata_particles\n\nloop_\n_rlnImageName #1\n_rlnCtfImage #2\n_rlnOpticsGroup #3\n" + rows)
    return rw


def ratchet(tmp_path, pair, half="A"):
    """A KRatchet whose check computation is a stub (no RELION)."""
    work = tmp_path / f"kr{half}"
    work.mkdir(exist_ok=True)
    (work / "sphere.mrc").write_bytes(b"")        # present: no relion_mask_create
    kr = krm.KRatchet(work, 5, np.arange(3), relion_work(tmp_path), None, half, pair.sync, N + 1, log=lambda m: None)
    kr.pair = pair
    kr._gold_compute = lambda A, B, d: (np.arange(5), np.full(5, 0.9), dict(stub=True))
    return kr


@pytest.fixture
def fast(monkeypatch):
    """KRatchet's waits poll every 5 s (2 s at a lock); here every 0.05 s."""
    monkeypatch.setattr(krm.time, "sleep", lambda s: REAL_SLEEP(min(s, 0.05)))


def pair(tmp_path, half, timeout_min=SHORT, beat_s=0.05):
    return kp.HalfPair(tmp_path / "sync", half, log=lambda m: None, log_file=f"/runs/half_{half}.out",
                       timeout_min=timeout_min, beat_s=beat_s)


def killed(p):
    """As if the process was killed: the heartbeat stops and nothing more is written."""
    p._stop.set()
    p._thread.join()
    p.state = "ended"                              # in memory only: close() and the exit hook then write nothing


def test_heartbeat_file_and_done(tmp_path):
    a = pair(tmp_path, "A").start()
    r = json.loads(a.heartbeat_file("A").read_text())
    assert r["state"] == "running" and r["half"] == "A" and r["pid"] == os.getpid() and r["log"] == "/runs/half_A.out"
    t1 = r["last"]
    REAL_SLEEP(0.3)
    assert json.loads(a.heartbeat_file("A").read_text())["last"] > t1        # the thread keeps writing
    a.close("done")
    assert json.loads(a.heartbeat_file("A").read_text())["state"] == "done"
    assert a.plan_file == tmp_path / "sync" / "pair_plan.json"
    assert a.gpu_turn().path == tmp_path / "sync" / "gpu.turn"


def test_killed_partner_stops_a_waiting_half(tmp_path, fast):
    b = pair(tmp_path, "B").start()
    a = pair(tmp_path, "A").start()
    REAL_SLEEP(0.1)
    killed(b)
    kr = ratchet(tmp_path, a)
    t0 = time.time()
    with pytest.raises(kp.PartnerGone, match=r"half B has not written since \d\d:\d\d \(limit 0.01 min.*half_B.out.*stopping half A"):
        kr.k_gold(np.tile(np.eye(3), (3, 1, 1)), np.zeros((3, 3)), tmp_path / "check")
    assert time.time() - t0 < 10
    a.close()


def test_partner_stopped_by_an_error_stops_it_at_once(tmp_path, fast):
    b = pair(tmp_path, "B", timeout_min=15).start()
    a = pair(tmp_path, "A", timeout_min=15).start()
    REAL_SLEEP(0.1)
    b.close("ended")
    kr = ratchet(tmp_path, a)
    t0 = time.time()
    with pytest.raises(kp.PartnerGone, match="half B stopped before it finished"):
        kr.k_gold(np.tile(np.eye(3), (3, 1, 1)), np.zeros((3, 3)), tmp_path / "check")
    assert time.time() - t0 < 5                    # not the 15 min limit
    a.close()


def test_killed_partner_holding_the_check_lock(tmp_path, fast):
    """The other half took the check's lock (it computes K) and was killed: before, this half waited without a limit."""
    b = pair(tmp_path, "B").start()
    a = pair(tmp_path, "A").start()
    REAL_SLEEP(0.1)
    np.savez(tmp_path / "sync" / "B_0000.npz", R=np.tile(np.eye(3), (3, 1, 1)), tau=np.zeros((3, 3)), idx=np.arange(3))
    (tmp_path / "sync" / "K_0000.lock").write_text("")
    killed(b)
    kr = ratchet(tmp_path, a)
    with pytest.raises(kp.PartnerGone, match="half B has not written since"):
        kr.k_gold(np.tile(np.eye(3), (3, 1, 1)), np.zeros((3, 3)), tmp_path / "check")
    a.close()


def test_slow_live_partner_is_waited_for(tmp_path, fast):
    """The other half writes its heartbeat but reaches the check later than the limit: this half waits and then computes."""
    b = pair(tmp_path, "B").start()
    a = pair(tmp_path, "A").start()

    def post_later():
        REAL_SLEEP(1.5)                            # longer than the 0.6 s limit
        np.savez(tmp_path / "sync" / "B_0000.npz", R=np.tile(np.eye(3), (3, 1, 1)), tau=np.zeros((3, 3)), idx=np.arange(3))
    threading.Thread(target=post_later).start()
    kr = ratchet(tmp_path, a)
    t0 = time.time()
    j, f, extra = kr.k_gold(np.tile(np.eye(3), (3, 1, 1)), np.zeros((3, 3)), tmp_path / "check")
    assert time.time() - t0 >= 1.4 and extra["computed_by"] == "A" and extra["stub"]
    a.close()
    b.close()


def test_finished_partner_is_not_gone(tmp_path):
    b = pair(tmp_path, "B").start()
    a = pair(tmp_path, "A").start()
    REAL_SLEEP(0.1)
    b.close("done")
    REAL_SLEEP(1.0)                                # older than the limit: done is not gone
    assert a.gone() is None
    a.check()
    a.close()


def test_resume_with_the_sync_folder_of_an_earlier_attempt(tmp_path):
    """Heartbeats left by an earlier attempt (an old running one, an old error) do not stop a half that starts now: until the
    other half starts again, the waits keep their earlier limits. When it starts, it is watched."""
    sync = tmp_path / "sync"
    sync.mkdir()
    old = time.time() - 3600
    for state in ("running", "ended"):
        (sync / "heartbeat_B.json").write_text(json.dumps(dict(half="B", pid=1, host="h", log="x", started=old - 60, last=old,
                                                               state=state)))
        a = pair(tmp_path, "A").start()
        assert a.partner() is None and a.gone() is None
        a.check()
        a.close()
    a = pair(tmp_path, "A").start()
    b = pair(tmp_path, "B").start()                # the other half starts again
    REAL_SLEEP(0.1)
    assert a.partner()["state"] == "running" and a.gone() is None
    killed(b)
    REAL_SLEEP(0.8)
    assert "half B has not written since" in a.gone()
    a.close()


def test_an_error_exit_writes_ended(tmp_path):
    """A half that stops with an error leaves state "ended" (the exit hook), so its partner stops at once."""
    code = ("import sys; from sfsc_refine.k_selection import pair as kp\n"
            f"p = kp.HalfPair({str(tmp_path / 'sync')!r}, 'B', log=print, log_file='x', timeout_min=15).start()\n"
            "raise RuntimeError('the half failed')\n")
    env = dict(os.environ, PYTHONPATH=os.path.join(os.path.dirname(kp.__file__), "..", ".."))
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert r.returncode == 1 and "the half failed" in r.stderr
    assert json.loads((tmp_path / "sync" / "heartbeat_B.json").read_text())["state"] == "ended"


def test_timeout_setting(tmp_path, monkeypatch):
    monkeypatch.setenv("SFSC_PARTNER_TIMEOUT_MIN", "2.5")
    assert kp.HalfPair(tmp_path / "sync", "A").timeout_s == 150.0
    monkeypatch.delenv("SFSC_PARTNER_TIMEOUT_MIN")
    assert kp.HalfPair(tmp_path / "sync", "A").timeout_s == 15 * 60.0
    with pytest.raises(ValueError):
        kp.HalfPair(tmp_path / "sync", "C")
