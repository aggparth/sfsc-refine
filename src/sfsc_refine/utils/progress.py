"""Progress of a run, written while it runs and readable for any run, older ones too.

One parser (`Arm.feed`) reads a half's log lines: live, as one more output of the log's tee (`Tracker`, in the pipelines and
the External job's halves), and afterwards from the log files (`sfsc-watch`, for runs made before this module). Kept per arm
(one half of one method on one set, named as in the log: c0/A/sfsc_globaldk_crab_gpu, ribosome_unaligned/B/...,
half A (RELION half 1)):
  status        starting, running, waiting (for the other half at a Dynamic-K check, or for the GPU turn), done, failed
  pass, step    the pass and the accepted steps in it; accepted (all passes); SFSC after the last accepted step; K
  check         the last Dynamic-K check: its number, K_new and K before -> after, seconds
  stops         why each pass ended (the objective's stop line)
  step time     median seconds per accepted step over the last 10 (from the [Ns] the objective prints with each step)
  ETA           rough, for the current pass only (`eta`)
  history       SFSC after every accepted step and K at every check: the end figure's data
  live only     start time and time of the last update; the process's resident and peak memory (/proc/self/status) and
                CuPy's GPU pool when CuPy is loaded; on failure, the error's last 15 lines

Files, beside the half's log (folder `logs`):
  progress.log          one line per event (arm start and end, pass end, stop, Dynamic-K checks, waits, failure) and a status
                        line every 10 accepted steps or 5 minutes; every half of the run appends to the same file
  progress/<arm>.json   the arm's state and history, rewritten at each update
When an arm ends (done or failed): in the run folder, README.md (or PROGRESS.md when a README.md not written here exists)
with the state of every arm there, and per set and method fig-progress_<set>_<method>.png / .pdf / .json: SFSC and K against
accepted steps, one line per half (`utils.figures`).
`sfsc-watch FOLDER [--follow] [--every=SECONDS]` prints the state of every arm of a run (results or logs folder, or an
External job folder).
Nothing here touches the computation; an error inside the tracker is reported once on stderr and the tracker stops.
"""
import json
import os
import re
import statistics
import sys
import time
import traceback
from pathlib import Path
from sfsc_refine.utils.errors import program

STATUS_EVERY_STEPS, STATUS_EVERY_S = 10, 300
TAIL = 15
STOP_REL = 1e-6                      # real_data.FAST_VARIANT["stop_rel"], for logs that do not say
MARK = "<!-- written by sfsc_refine.utils.progress -->"

_KEY = r"(?P<key>[^\]\s]+/[^\]\s]+)"
_DK = r"^\[(?:dynamic K|kr)\] "          # Dynamic K's lines; "[kr]" and "A-vs-B" in logs written until 10 Dec 2026
RX = dict(
    start=re.compile(r"^\[" + _KEY + r"\] (?P<n>\d+) particles, start (?P<hm>\d\d:\d\d)"),
    done=re.compile(r"^\[" + _KEY + r"\] done in (?P<min>[\d.]+) min: K (?P<K>\d+)(?P<k0> \(from K0 \d+\))?, accepted (?P<acc>\d+)"),
    skipped=re.compile(r"^\[" + _KEY + r"\] done before; skipped"),
    ext_start=re.compile(r"^(?P<n>\d+) particles loaded in"),
    ext_done=re.compile(r"^\[done\]\s*$"),
    prepared=re.compile(r"^\[ga\] objective prepared in"),
    resumed_pass=re.compile(r"^\[fast\] resumed before pass (?P<p>\d+)"),
    resumed_step=re.compile(r"^\[ga\] resumed from the checkpoint: (?P<k>\d+) accepted steps"),
    accepted=re.compile(r"^\[ga\] accepted (?P<k>\d+): SFSC (?P<J>[-+\d.eE]+).*\[(?P<s>\d+)s\]\s*$"),
    stop=re.compile(r"^\[ga\] stop: (?P<why>.+?)\s*$"),
    cancel=re.compile(r"^\[ga\] stop cancelled: K rose to (?P<K>\d+)"),
    pass_end=re.compile(r"^\[fast\] pass (?P<p>\d+): K (?P<K>\d+), box \d+, (?P<acc>\d+) accepted"),
    k0=re.compile(_DK + r"K0 (?:from RELION's (?:A-vs-B FSC|FSC between halves) at the start poses )?= (?P<K>\d+)"),
    check=re.compile(_DK + r"(?P<final>FINAL check at the converged poses|check) (?P<seq>\d+) \(pass (?P<p>\d+), step (?P<s>\d+)\): "
                     r"K_new (?P<kn>\d+), K (?P<ko>\d+) -> (?P<k>\d+).*\[(?P<sec>\d+)s\]\s*$"),
    wait_half=re.compile(_DK + r"check (?P<seq>\d+): waiting for half (?P<o>\S+)"),
    wait_gpu=re.compile(_DK + r"waiting for the GPU turn"),
    traceback=re.compile(r"^Traceback \(most recent call last\):"),
)


def eta(J_pass, step_s, stop_rel=STOP_REL, cap=None):
    """(steps, seconds) left in the current pass, rough (c: an extrapolation, not a prediction), or None. A pass stops when the
    last 10 accepted steps raised J by less than stop_rel x |J| (real_data.FAST_VARIANT) or at the cap. The 10-step gains
    g_i = J_i - J_(i-10) of the last 20 accepted steps are fitted by log g = a + b i; when they shrink (b < 0) the steps to the
    threshold are (log(stop_rel |J|) - log g_last) / b (not past the cap), times the median step time. None with fewer than 5
    positive gains, gains that do not shrink, or no step time. Later passes are not counted."""
    import math
    if not J_pass or not step_s:
        return None
    gains = [(i, J_pass[i] - J_pass[i - 10]) for i in range(max(10, len(J_pass) - 20), len(J_pass))]
    gains = [(i, g) for i, g in gains if g > 0]
    if len(gains) < 5:
        return None
    xs, ys = [i for i, _ in gains], [math.log(g) for _, g in gains]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    if b >= 0:
        return None
    thr = stop_rel * abs(J_pass[-1])
    g_now = math.exp(my + b * (len(J_pass) - 1 - mx))
    steps = max(0, math.ceil((math.log(thr) - math.log(g_now)) / b)) if g_now > thr else 0
    if cap is not None:
        steps = min(steps, max(0, cap - len(J_pass)))
    return steps, steps * statistics.median(step_s[-10:])


class Arm:
    """The state of one arm, updated from its log lines (`feed`)."""

    def __init__(self, key, n=None):
        self.key, self.n = key, n
        self.status, self.waiting_for = "starting", None
        self.pass_, self.step, self._next_pass = 0, 0, None
        self.pass_acc, self.stops = {}, {}
        self.J = self.K = self.check = self.minutes = self.error = None
        self.step_s, self._last_s = [], None
        self.steps, self.passes, self.Js = [], [], []          # every accepted step: total accepted, pass, J
        self.k_steps, self.Ks = [], []                          # every K: total accepted when it was set, K
        self.resumed = False
        self._tb = None                                         # lines of a traceback being read from a log

    @property
    def accepted(self):
        return sum(self.pass_acc.values())

    def _k(self, K):
        self.K = int(K)
        self.k_steps.append(self.accepted)
        self.Ks.append(self.K)

    def feed(self, s):
        """One log line -> (kind, text for progress.log or None); kind None when the line says nothing about progress."""
        if self._tb is not None:                                # the rest of a traceback in a log
            self._tb.append(s)
            self.error = "\n".join(self._tb[-TAIL:])
            return None, None
        m = RX["accepted"].match(s)
        if m:
            if self.pass_ == 0:
                self.pass_ = 1
            k, J, sec = int(m["k"]), float(m["J"]), int(m["s"])
            if self._last_s is not None and sec >= self._last_s:
                self.step_s = (self.step_s + [sec - self._last_s])[-50:]
            self._last_s = sec
            self.step, self.J = k, J
            self.pass_acc[self.pass_] = k
            self.steps.append(self.accepted)
            self.passes.append(self.pass_)
            self.Js.append(J)
            self.status, self.waiting_for = "running", None
            return "step", None
        if RX["prepared"].match(s):
            self.pass_ = self._next_pass or self.pass_ + 1
            self._next_pass, self.step, self._last_s = None, 0, None
            self.status, self.waiting_for = "running", None
            return "pass", None
        m = RX["check"].match(s)
        if m:
            self.check = dict(seq=int(m["seq"]), final=m["final"] != "check", K_new=int(m["kn"]), K_before=int(m["ko"]),
                              K=int(m["k"]), seconds=int(m["sec"]))
            self._k(m["k"])
            self.status, self.waiting_for = "running", None
            what = "final check" if self.check["final"] else "check"
            return "event", (f"{what} {m['seq']} (pass {m['p']}, step {m['s']}): K_new {m['kn']}, K {m['ko']} -> {m['k']}, "
                             f"{m['sec']} s")
        m = RX["wait_half"].match(s)
        if m:
            self.status, self.waiting_for = "waiting", f"half {m['o']} (check {m['seq']})"
            return "event", f"waiting for half {m['o']} at check {m['seq']}"
        if RX["wait_gpu"].match(s):
            self.status, self.waiting_for = "waiting", "the GPU turn"
            return "event", "waiting for the GPU turn"
        m = RX["stop"].match(s)
        if m:
            self.stops[self.pass_] = m["why"]
            return "event", f"pass {self.pass_} stops: {m['why']}"
        m = RX["cancel"].match(s)
        if m:
            self._k(m["K"])
            return "event", f"stop cancelled: K rose to {m['K']}"
        m = RX["pass_end"].match(s)
        if m:
            p = int(m["p"])
            self.pass_acc[p] = int(m["acc"])
            if self.K is None:                                  # the pass's starting K: used only in a log without [kr] lines
                self._k(m["K"])
            return "event", f"pass {p} ended: {m['acc']} accepted, K {m['K']}"
        m = RX["k0"].match(s)
        if m:
            self._k(m["K"])
            return "event", f"K0 {m['K']}"
        m = RX["resumed_pass"].match(s)
        if m:
            self._next_pass, self.resumed = int(m["p"]), True
            return "event", f"resumed before pass {m['p']}"
        m = RX["resumed_step"].match(s)
        if m:
            self.step, self.resumed = int(m["k"]), True
            self.pass_acc[self.pass_ or 1] = self.step
            return "event", f"resumed at step {m['k']} of pass {self.pass_}"
        m = RX["done"].match(s)
        if m:
            self.status, self.waiting_for, self.minutes = "done", None, float(m["min"])
            if self.K is None or (m["k0"] and self.K != int(m["K"])):    # before 10 Dec the line gave the starting K
                self._k(m["K"])
            return "end", f"done in {m['min']} min: K {self.K}, accepted {m['acc']}"
        if RX["ext_done"].match(s):
            self.status, self.waiting_for = "done", None
            return "end", f"done: K {self.K}, accepted {self.accepted}"
        if RX["skipped"].match(s):
            self.status = "done before"
            return "end", "done before; skipped"
        m = RX["ext_start"].match(s)
        if m:
            self.n = int(m["n"])
            return None, None
        if RX["traceback"].match(s):
            self.status, self._tb = "failed", [s]
            self.error = s
            return "end", "FAILED (traceback in the log)"
        return None, None

    def as_dict(self, stop_rel=STOP_REL, cap=None):
        cur = [J for J, p in zip(self.Js, self.passes) if p == self.pass_]
        e = eta(cur, self.step_s, stop_rel, cap) if self.status in ("running", "waiting") else None
        return dict(key=self.key, n=self.n, status=self.status, waiting_for=self.waiting_for, pass_=self.pass_, step=self.step,
                    accepted=self.accepted, accepted_per_pass={str(k): v for k, v in sorted(self.pass_acc.items())},
                    SFSC=self.J, K=self.K, check=self.check, stops={str(k): v for k, v in self.stops.items()},
                    step_s=statistics.median(self.step_s[-10:]) if self.step_s else None,
                    eta_pass=None if e is None else dict(steps=e[0], seconds=round(e[1])), minutes=self.minutes,
                    resumed=self.resumed, error=self.error,
                    history=dict(steps=self.steps, pass_=self.passes, SFSC=self.Js), k_history=dict(steps=self.k_steps, K=self.Ks))


def parse(lines, arm=None):
    """Arms from a log's lines (offline): the pipelines' logs name their arms; an External job half's log is one arm `arm`
    (its lines start with "[<arm>] ")."""
    arms, cur = [], None
    prefix = None if arm is None else f"[{arm}] "
    if arm is not None:
        cur = Arm(arm)
        arms.append(cur)
    for s in lines:
        s = s.rstrip("\n")
        if prefix and s.startswith(prefix):
            s = s[len(prefix):]
        m = RX["start"].match(s) or RX["skipped"].match(s)
        if m and (cur is None or cur.key != m["key"] or cur.status in ("done", "done before", "failed")):
            cur = Arm(m["key"], int(m["n"]) if "n" in m.groupdict() else None)
            arms.append(cur)
        if cur is not None:
            cur.feed(s)
    return arms


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def _memory():
    out = {}
    try:
        for ln in open("/proc/self/status"):
            if ln.startswith(("VmRSS:", "VmHWM:")):
                out["rss_gb" if ln.startswith("VmRSS") else "peak_rss_gb"] = round(int(ln.split()[1]) / 2 ** 20, 2)
    except OSError:
        pass
    cp = sys.modules.get("cupy")
    if cp is not None:
        try:
            pool = cp.get_default_memory_pool()
            out.update(gpu_pool_used_gb=round(pool.used_bytes() / 2 ** 30, 2), gpu_pool_held_gb=round(pool.total_bytes() / 2 ** 30, 2))
        except Exception:                                     # noqa: BLE001 (no device: nothing to report)
            pass
    return out


def _hms(sec):
    if sec is None:
        return "-"
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def status_text(d):
    """One arm's state in one line (progress.log, run.out)."""
    st = d["status"]
    if st == "starting":
        return "starting"
    if st in ("done", "done before", "failed"):
        s = f"{st}; passes {d['pass_']}, accepted {d['accepted']}, K {d['K']}"
        if st == "failed" and (d.get("error") or "").strip():
            s += "; " + d["error"].strip().splitlines()[-1]
        return s
    s = f"pass {d['pass_']} step {d['step']} (accepted {d['accepted']}), SFSC {d['SFSC']:.5f}, K {d['K']}" if d["SFSC"] is not None \
        else f"pass {d['pass_']}, K {d['K']}"
    if d.get("step_s"):
        s += f", {d['step_s']:.0f} s/step"
    s += f", {d['status']}" + (f" for {d['waiting_for']}" if d.get("waiting_for") else "")
    if d.get("eta_pass"):
        s += f", this pass about {d['eta_pass']['steps']} more steps ({_hms(d['eta_pass']['seconds'])}, rough)"
    return s


class Tracker:
    """Live progress of the arms of one process (module docstring). Use as a stream (the log tee's third output) or feed
    lines with `line`; `wrap(log)` returns a log function that also feeds the tracker. As a context manager it records a
    failure (the exception's last lines) and writes the run's README and figures."""

    def __init__(self, logs, run_dir=None, arm=None, cap=None, stop_rel=STOP_REL):
        self.logs = Path(logs)
        self.run_dir = None if run_dir is None else Path(run_dir)
        self.cap, self.stop_rel = cap, stop_rel
        self.arms, self.arm, self._buf, self._ok = [], None, "", True
        self.prefix = None if arm is None else f"[{arm}] "
        self._status_at = (0, time.time())
        self.started = {}
        self._guard(lambda: (self.logs / "progress").mkdir(parents=True, exist_ok=True))
        if arm is not None:
            self._guard(lambda: self._new(arm))

    # ------------------------------------------------------------------ stream interface (the log's tee)
    def write(self, data):
        self._buf += data
        while "\n" in self._buf:
            s, self._buf = self._buf.split("\n", 1)
            self.line(s)
        return len(data)

    def flush(self):
        pass

    def wrap(self, log):
        def f(*m):
            log(*m)
            self.line(" ".join(str(x) for x in m))
        return f

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is not None and self.arm is not None and self.arm.status not in ("done", "done before"):
            def failed():
                self.arm.status, self.arm.waiting_for = "failed", None
                self.arm.error = "".join(traceback.format_exception(et, ev, tb)).rstrip().splitlines()[-TAIL:]
                self.arm.error = "\n".join(self.arm.error)
                self._event(f"FAILED: {str(ev).strip().splitlines()[0] if str(ev).strip() else et.__name__}")
                self._save()
                self._finish()
            self._guard(failed)
        return False

    # ------------------------------------------------------------------ internals
    def _guard(self, f):
        if not self._ok:
            return None
        try:
            return f()
        except Exception as e:                                 # noqa: BLE001 (progress never fails a run)
            self._ok = False
            print(f"[progress] stopped after an error in the progress tracker (the run continues): {e!r}", file=sys.stderr, flush=True)
            return None

    def line(self, s):
        self._guard(lambda: self._line(s))

    def _line(self, s):
        if self.prefix and s.startswith(self.prefix):
            s = s[len(self.prefix):]
        m = RX["start"].match(s) or RX["skipped"].match(s)
        if m and self.prefix is None and (self.arm is None or self.arm.key != m["key"]
                                          or self.arm.status in ("done", "done before", "failed")):
            self._new(m["key"], int(m["n"]) if "n" in m.groupdict() else None)
        if self.arm is None:
            return
        kind, text = self.arm.feed(s)
        if kind is None:
            return
        if text:
            self._event(text)
        if kind == "step":
            n0, t0 = self._status_at
            if self.arm.accepted - n0 >= STATUS_EVERY_STEPS or time.time() - t0 >= STATUS_EVERY_S:
                self._event(status_text(self._dict()))
                self._status_at = (self.arm.accepted, time.time())
        self._save()
        if kind == "end":
            self._finish()

    def _new(self, key, n=None):
        self.arm = Arm(key, n)
        self.arms.append(self.arm)
        self.started[key] = time.time()
        self._status_at = (0, time.time())
        self._event("start" + ("" if n is None else f": {n} particles"))
        self._save()

    def _event(self, text):
        with open(self.logs / "progress.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {self.arm.key}  {text}\n")

    def _dict(self):
        d = self.arm.as_dict(self.stop_rel, self.cap)
        t0 = self.started.get(self.arm.key)
        d.update(live=True, started=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)), updated=time.time(),
                 elapsed_s=round(time.time() - t0), cap=self.cap, stop_rel=self.stop_rel, memory=_memory(), pid=os.getpid())
        return d

    def _save(self):
        p = self.logs / "progress" / f"{_safe(self.arm.key)}.json"
        tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self._dict(), indent=1, default=str))
        os.replace(tmp, p)

    def _finish(self):
        if self.run_dir is not None:
            write_summary(self.run_dir, load(self.logs))


# ---------------------------------------------------------------------- reading a run (any age)
def load(folder):
    """Every arm's state in a folder: the progress JSONs if there are any, else parsed from its logs (pipelines' *.log, the
    External job's run_half<h>.out). Each is a dict (Arm.as_dict) with `source`."""
    folder = Path(folder)
    js = sorted((folder / "progress").glob("*.json"))
    if js:
        out = []
        for p in js:
            try:
                out.append(dict(json.loads(p.read_text()), source=str(p)))
            except (OSError, ValueError):
                pass
        return out
    out = []
    for p in sorted(folder.glob("run_half*.out")):
        h = int(re.match(r"run_half(\d+)\.out", p.name)[1])
        lines = open(p, encoding="utf-8", errors="replace").read().splitlines()
        old = f"half {h}"                    # the External job's name of the half until 10 Dec 2026; since: relion.external_job
        arm = old if any(s.startswith(f"[{old}] ") for s in lines[:50]) else f"half {'AB'[h - 1]} (RELION half {h})"   # .half_label
        for a in parse(lines, arm=arm):
            out.append(dict(a.as_dict(), source=str(p), updated=p.stat().st_mtime, live=False))
    for p in sorted(folder.glob("*.log")):
        if p.name == "progress.log":
            continue
        for a in parse(open(p, encoding="utf-8", errors="replace")):
            out.append(dict(a.as_dict(), source=str(p), updated=p.stat().st_mtime, live=False))
    return out


def table(arms, now=None):
    now = time.time() if now is None else now
    rows = [("arm", "status", "pass", "step", "accepted", "SFSC", "K", "last check", "s/step", "elapsed", "updated", "pass ETA (rough)")]
    for d in arms:
        c = d.get("check")
        rows.append((d["key"], d["status"] + (f" ({d['waiting_for']})" if d.get("waiting_for") else ""), str(d["pass_"]), str(d["step"]),
                     str(d["accepted"]), "-" if d["SFSC"] is None else f"{d['SFSC']:.5f}", "-" if d["K"] is None else str(d["K"]),
                     "-" if not c else f"{c['seq']}: {c['K_before']} -> {c['K']} (K_new {c['K_new']})",
                     "-" if not d.get("step_s") else f"{d['step_s']:.0f}",
                     _hms(d.get("elapsed_s")) if d.get("live") else ("-" if d.get("minutes") is None else f"{d['minutes']:.1f} min"),
                     "-" if not d.get("updated") else f"{_hms(now - d['updated'])} ago",
                     "-" if not d.get("eta_pass") else f"{d['eta_pass']['steps']} steps, {_hms(d['eta_pass']['seconds'])}"))
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(x.ljust(w[i]) for i, x in enumerate(r)).rstrip() for r in rows]
    for d in arms:
        if d["status"] == "failed" and d.get("error"):
            lines += ["", f"{d['key']} failed; last lines:", d["error"]]
    return "\n".join(lines)


def figures(run_dir, arms):
    """Per set and method: SFSC after each accepted step (one segment per pass: the re-centring between passes changes J)
    and K, against accepted steps over all passes, one line per half. Returns the figure names."""
    from sfsc_refine.utils import figures as fg
    groups = {}
    for d in arms:
        parts = d["key"].split("/")
        g, half = ((parts[0], "/".join(parts[2:])), parts[1]) if len(parts) >= 3 else (("job", "sfsc-refiner"), d["key"])
        groups.setdefault(g, []).append((half, d))
    made = []
    for (st, method), items in sorted(groups.items()):
        if not any(d["history"]["steps"] for _, d in items):
            continue
        plt = fg.plt_style()
        fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
        data = {}
        for i, (half, d) in enumerate(sorted(items, key=lambda x: x[0])):
            col, h, k = fg.SLOT[i % len(fg.SLOT)], d["history"], d["k_history"]
            ls = "-" if i == 0 else "--"                        # K is shared by the halves: the second line dashed, both seen
            name = half if half.startswith("half") else f"half {half}"
            for j, p in enumerate(sorted(set(h["pass_"]))):
                xs = [s for s, q in zip(h["steps"], h["pass_"]) if q == p]
                ys = [J for J, q in zip(h["SFSC"], h["pass_"]) if q == p]
                ax[0].plot(xs, ys, color=col, lw=1.5, label=name if j == 0 else None)
            if k["steps"]:
                end = max(k["steps"][-1], h["steps"][-1] if h["steps"] else 0)
                ax[1].step(k["steps"] + [end], k["K"] + [k["K"][-1]], where="post", color=col, lw=1.5, ls=ls, label=name)
            data[name] = dict(history=h, k_history=k)
        ax[0].set(xlabel="accepted steps (all passes)", ylabel="SFSC", title=f"{st} / {method}: SFSC")
        ax[1].set(xlabel="accepted steps (all passes)", ylabel="K (shells)", title="K")
        from matplotlib.ticker import MaxNLocator
        ax[1].yaxis.set_major_locator(MaxNLocator(integer=True))
        for a in ax:
            a.legend(fontsize=9)
        made.append(fg.save(fig, Path(run_dir), _safe(f"progress_{st}_{method}"), data))
    return made


def write_summary(run_dir, arms):
    """README.md (or PROGRESS.md beside a README.md not written here) and the figures, in the run folder."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    made = figures(run_dir, arms)
    lines = [MARK, f"# {run_dir.name}: progress", "",
             f"Written {time.strftime('%Y-%m-%d %H:%M:%S')} by sfsc_refine.utils.progress; live view: `sfsc-watch` with this folder.", "",
             "| Arm | Status | Passes | Accepted steps per pass | SFSC (last accepted) | K | Time |", "|---|---|---|---|---|---|---|"]
    for d in arms:
        per = ", ".join(f"{v}" for _, v in sorted(d["accepted_per_pass"].items(), key=lambda x: int(x[0]))) or "-"
        tm = f"{d['minutes']:.1f} min" if d.get("minutes") is not None else _hms(d.get("elapsed_s"))
        J = "-" if d["SFSC"] is None else f"{d['SFSC']:.5f}"
        lines.append(f"| {d['key']} | {d['status']} | {d['pass_']} | {per} | {J} | {d['K']} | {tm} |")
    for d in arms:
        if d["status"] == "failed" and d.get("error"):
            lines += ["", f"{d['key']} failed; last lines of the error:", "", "```", d["error"], "```"]
    for m in made:
        lines += ["", f"![{m}]({m}.png)", "",
                  f"{m}: SFSC after every accepted step (left; one segment per pass, since re-centring between passes changes J) "
                  f"and K (right), against accepted steps over all passes; one line per half. Data: {m}.json."]
    readme = run_dir / "README.md"
    if readme.exists() and not readme.read_text(errors="replace").startswith(MARK):
        readme = run_dir / "PROGRESS.md"
    tmp = readme.with_name(readme.name + f".{os.getpid()}.tmp")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, readme)
    return readme


def resolve(arg):
    """The folders to read for FOLDER: itself (or the run of that name under the results and logs homes), and its twin under
    the other home (a run's results and logs folders have the same path below their homes)."""
    p = Path(arg)
    cands = [p] if p.is_dir() else []
    try:
        from sfsc_refine.utils import paths as runs
        if not cands and not p.is_absolute():
            for home in (runs.RESULTS_HOME, runs.LOGS_HOME):
                try:
                    cands.append(Path(home / arg))
                except (SystemExit, ValueError):                # not a run name
                    pass
        for a, b in ((runs.RESULTS_HOME, runs.LOGS_HOME), (runs.LOGS_HOME, runs.RESULTS_HOME)):
            for c in list(cands):
                try:
                    cands.append(Path(str(b)) / c.resolve().relative_to(Path(str(a)).resolve()))
                except (ValueError, OSError):
                    pass
    except Exception:                                          # noqa: BLE001 (no settings: the folder alone)
        pass
    out, seen = [], set()
    for c in cands:
        if c.is_dir() and c.resolve() not in seen:
            seen.add(c.resolve())
            out.append(c)
    return out


def _options():
    from sfsc_refine.utils.cli import Options
    return Options(values=("every",), flags=("follow",), positional=1, prog="sfsc-watch")


OPTIONS = _options()


@program
def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if any(a in ("-h", "--help") for a in argv):
        print("sfsc-watch FOLDER [--follow] [--every=SECONDS]\n\n" + __doc__)
        return 0
    opts = OPTIONS.parse(argv)
    if "--follow" in argv:
        opts["follow"] = "1"
    pos = [a for a in argv if not a.startswith("--")]
    if len(pos) != 1:
        raise SystemExit("sfsc-watch FOLDER [--follow] [--every=SECONDS]")
    every = float(opts.get("every", 30))
    while True:
        folders = resolve(pos[0])
        if not folders:
            raise SystemExit(f"{pos[0]}: no such folder")
        arms = []
        for f in folders:
            arms = load(f)
            if arms:
                break
        print(f"{folders[0]}  ({time.strftime('%Y-%m-%d %H:%M:%S')})")
        print(table(arms) if arms else "no progress files and no logs with arms here")
        if "follow" not in opts or (arms and all(d["status"] in ("done", "done before", "failed") for d in arms)):
            return 0
        print(flush=True)
        time.sleep(every)


if __name__ == "__main__":
    sys.exit(main())
