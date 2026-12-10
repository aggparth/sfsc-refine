"""The two halves of a Dynamic-K run as one pair, seen from one half (`HalfPair`, phase 3 step 4, 11 Dec 2026).

The halves of a between-halves run share a sync folder: their poses at each K check and the K of each check (`KRatchet`), the
pair's plan (pair_plan.json, `plan.choose`), the GPU turn (gpu.turn, `GpuTurn`) and one heartbeat file per half. `HalfPair`
holds that folder for one half: the plan file, the GPU turn, the starting K between halves (`kratchet.gold_k0`, cached where
the caller says, as before) and the heartbeat.

Heartbeat: heartbeat_<half>.json (host, process, its log, started, last, state) is written every BEAT_S seconds by a background
thread, so a long GPU step or a long RELION check keeps it fresh. When the half ends it writes state "done" (finished) or
"ended" (stopped before it finished, by an error). A killed process (SIGKILL, SIGTERM, the machine) writes nothing: its last
write gets old.

The partner is gone when its heartbeat was written after this half started (so it belongs to the partner's current attempt)
and either its state is "ended", or its last write is older than the setting partner_timeout_min (15 minutes). A partner with
no heartbeat since this half started has not started (again) yet: the waits keep their earlier limits (4 h at a check, 12 h
with GPU turns). `check()` raises `PartnerGone`; `KRatchet` calls it while it waits for the partner at a check.

A check's lock (K_<seq>.lock, taken by the half that computes that check) names its owner (`owner()`). A lock is left from an
earlier attempt (`stale_lock`: the waiting half removes it and goes on) when it names an earlier attempt of either half, or the
partner's attempt that has ended or not written for partner_timeout_min; a lock without an owner (written before 11 Dec 2026)
when it is older than both running halves' starts. Before, a resumed pipeline pair waited without end on such a lock (the
External job's parent removes them before its halves start).
Nothing in the computation changes.
"""
import atexit
import json
import os
import socket
import threading
import time
from pathlib import Path

BEAT_S = 60.0                        # seconds between heartbeat writes
TIMEOUT_MIN = 15.0                   # default of the setting partner_timeout_min


class PartnerGone(RuntimeError):
    """The other half of the pair stopped: its heartbeat says it ended, or it has not written for partner_timeout_min."""


def _hm(t):
    return time.strftime("%H:%M", time.localtime(t))


def _stdout_file():
    """The file this process's standard output goes to (Linux; a run's half_X.out), or None."""
    try:
        p = os.readlink("/proc/self/fd/1")
        return p if p.startswith("/") else None
    except OSError:
        return None


class HalfPair:
    """One half's view of the pair: sync folder, plan file, GPU turn, starting K, heartbeat. `start()` begins the heartbeat;
    `close("done")` after the half finished (an exit without it writes "ended")."""

    def __init__(self, sync, half, log=print, log_file=None, timeout_min=None, beat_s=BEAT_S):
        if half not in ("A", "B"):
            raise ValueError(f"half {half!r}: A or B")
        self.sync, self.half, self.log = Path(sync), half, log
        self.other = "B" if half == "A" else "A"
        self.log_file = str(log_file) if log_file is not None else _stdout_file()
        if timeout_min is None:
            from sfsc_refine import config
            v = config.get("partner_timeout_min")
            timeout_min = TIMEOUT_MIN if v in (None, "") else float(v)
        self.timeout_s, self.beat_s = 60.0 * float(timeout_min), float(beat_s)
        self.started, self.state = None, None
        self._stop, self._thread, self._lock = threading.Event(), None, threading.Lock()

    # ------------------------------------------------------------------ what the pair shares
    @property
    def plan_file(self):
        return self.sync / "pair_plan.json"

    def heartbeat_file(self, half):
        return self.sync / f"heartbeat_{half}.json"

    def gpu_turn(self):
        from sfsc_refine.k_selection import kratchet as krm
        return krm.GpuTurn(self.sync / "gpu.turn", log=self.log)

    def starting_k(self, cache, work, A, B, relion_work, Q, D):
        """kratchet.gold_k0 (both halves' start poses; cached at `cache`, computed once)."""
        from sfsc_refine.k_selection import kratchet as krm
        return krm.gold_k0(cache, work, A, B, relion_work, Q, D, log=self.log)

    # ------------------------------------------------------------------ heartbeat
    def _write(self):
        with self._lock:
            rec = dict(half=self.half, host=socket.gethostname(), pid=os.getpid(), log=self.log_file, started=self.started,
                       last=time.time(), state=self.state)
            f = self.heartbeat_file(self.half)
            tmp = f.with_name(f.name + f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(rec))
            os.replace(tmp, f)

    def _beat(self):
        said = False
        while not self._stop.wait(self.beat_s):
            try:
                self._write()
            except OSError as e:                     # a full or vanished disk: say it once, keep the half running
                if not said:
                    self.log(f"[pair] heartbeat not written: {e!r}")
                    said = True

    def start(self):
        self.sync.mkdir(parents=True, exist_ok=True)
        self.started, self.state = time.time(), "running"
        self._write()
        self._thread = threading.Thread(target=self._beat, name=f"heartbeat-{self.half}", daemon=True)
        self._thread.start()
        atexit.register(self._at_exit)
        return self

    def close(self, state="done"):
        """Stop the heartbeat and leave `state` ("done": this half finished; "ended": it stopped before)."""
        if self.state in (None, "done", "ended"):
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self.state = state
        try:
            self._write()
        except OSError:
            pass

    def _at_exit(self):
        self.close("ended")

    # ------------------------------------------------------------------ the partner
    def partner(self):
        """The partner's heartbeat record, or None (none, unreadable, or written before this half started)."""
        try:
            r = json.loads(self.heartbeat_file(self.other).read_text())
        except (OSError, ValueError):
            return None
        if self.started is None or float(r.get("last", 0)) < self.started:
            return None                                  # an earlier attempt, or not started yet: the earlier limits apply
        return r

    def owner(self):
        """What a check's lock taken by this half records (stale_lock reads it)."""
        return dict(half=self.half, pid=os.getpid(), host=socket.gethostname(), started=self.started)

    def _heartbeat(self, half):
        try:
            return json.loads(self.heartbeat_file(half).read_text())
        except (OSError, ValueError):
            return None

    def stale_lock(self, path, now=None):
        """Why the check's lock `path` is left from an earlier attempt (it can be removed), or None while a running half may
        hold it."""
        try:
            mtime, txt = os.stat(path).st_mtime, Path(path).read_text()
        except OSError:
            return None                                  # gone meanwhile: the caller tries again
        try:
            own = json.loads(txt) if txt.strip() else {}
        except ValueError:                               # being written: the owner is running
            return None
        now = time.time() if now is None else now
        if own.get("half") == self.half:                 # this half holds a lock only while it computes, in k_gold
            return None if own.get("started") == self.started else f"an earlier attempt of half {self.half} took it"
        hb = self._heartbeat(self.other)
        if own.get("half") == self.other:
            if hb is None or hb.get("started") != own.get("started"):
                return f"an earlier attempt of half {self.other} took it"
            if hb.get("state") in ("ended", "done"):
                return f"the attempt of half {self.other} that took it has ended"
            if now - float(hb.get("last", 0)) > self.timeout_s:
                return f"the attempt of half {self.other} that took it has not written since {_hm(float(hb['last']))}"
            return None
        if hb is not None and self.started is not None and float(hb.get("last", 0)) >= self.started and \
                mtime + 2 < min(self.started, float(hb.get("started", 0))):     # 2 s: FAT file systems keep even seconds
            return "it has no owner and is older than both running halves"
        return None

    def gone(self, now=None):
        """Why the partner is gone, or None while it runs, has finished, or has not started since this half did."""
        r = self.partner()
        if r is None or r.get("state") == "done":
            return None
        now = time.time() if now is None else now
        where = f"its log: {r.get('log') or '?'}; process {r.get('pid')} on {r.get('host')}"
        if r.get("state") == "ended":
            return f"half {self.other} stopped before it finished at {_hm(r['last'])} ({where})"
        if now - float(r["last"]) > self.timeout_s:
            return (f"half {self.other} has not written since {_hm(r['last'])} (limit {self.timeout_s / 60:g} min, setting "
                    f"partner_timeout_min; {where})")
        return None

    def check(self):
        """Raise PartnerGone if the partner is gone (called while this half waits for it)."""
        why = self.gone()
        if why is not None:
            self.log(f"[pair] {why}; stopping half {self.half}")
            raise PartnerGone(f"{why}; stopping half {self.half}")
