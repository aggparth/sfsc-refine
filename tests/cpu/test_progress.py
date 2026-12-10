"""Progress (sfsc_refine.utils.progress): the log parser on lines in the formats the code prints, the live tracker (progress.log,
progress/<arm>.json, README.md and the figure), a failure, the External job's half logs, the rough ETA, sfsc-watch, and that the
log formats the parser reads are still the ones in the source (a changed format must change progress.RX with it)."""
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from sfsc_refine.utils import progress as pg

SRC = Path(pg.__file__).resolve().parents[1]
KEY = "c0/A/trans_globaldk_crab_gpu"


def pipeline_log(key=KEY, steps=(12, 5), done=True):
    """A half's log as the simulated pipeline writes it: K0, pass 1 with a check at step 10, a wait, pass 2, the end."""
    L = ["[plan] advisory: objective stream", f"[{key}] 250 particles, start 15:02; from relion iteration 0 (best, best)",
         "[kr] K0 from RELION's A-vs-B FSC at the start poses = 20 (last RELION shell 21 of box 90) [95s]"]
    J = 20.5
    for p, n in enumerate(steps, 1):
        L.append("[ga] objective prepared in 3s (arm os1o1, mask soft, shells 1-20, alpha 0.002)")
        for k in range(1, n + 1):
            J += 0.01 / k
            L.append(f"[ga] accepted {k}: SFSC {J:.5f}, mean step 0.0100 deg, mean shift step 0.0030 vox [{12 * k}s]")
            if p == 1 and k == 10:
                L.append("[kr] check 1: waiting for half B")
                L.append("[kr] check 1 (pass 1, step 10): K_new 22, K 20 -> 22 [172s]")
        L.append("[ga] stop: the last 10 accepted steps raised J by 1.2e-05 (< 1e-06 x |J|)")
        L.append(f"[fast] pass {p}: K 22, box 91, {n} accepted; largest raw shift 0.97 vox; 126 particles to re-centre [2.9 min]")
    if done:
        L.append(f"[{key}] done in 10.1 min: K 22 (from K0 20), accepted {sum(steps)}, passes {len(steps)}")
    return L


def test_parse_a_pipeline_log():
    (a,) = pg.parse(pipeline_log())
    d = a.as_dict()
    assert (d["key"], d["n"], d["status"], d["pass_"], d["accepted"], d["K"]) == (KEY, 250, "done", 2, 17, 22)
    assert d["accepted_per_pass"] == {"1": 12, "2": 5} and d["minutes"] == 10.1
    assert d["check"] == dict(seq=1, final=False, K_new=22, K_before=20, K=22, seconds=172)
    assert d["k_history"] == dict(steps=[0, 10], K=[20, 22])
    assert d["history"]["steps"] == list(range(1, 18)) and d["history"]["pass_"] == [1] * 12 + [2] * 5
    assert d["step_s"] == 12 and d["stops"]["1"].startswith("the last 10 accepted steps")


def test_two_arms_in_one_log_and_a_waiting_half():
    arms = pg.parse(pipeline_log() + pipeline_log("c0/B/trans_globaldk_crab_gpu", steps=(10,), done=False)[:-3])
    assert [a.key for a in arms] == [KEY, "c0/B/trans_globaldk_crab_gpu"]
    b = arms[1].as_dict()
    assert b["status"] == "waiting" and b["waiting_for"] == "half B (check 1)" and b["pass_"] == 1 and b["step"] == 10


def test_live_tracker_files_readme_and_figure(tmp_path):
    logs, run = tmp_path / "logs", tmp_path / "run"
    lines = pipeline_log()
    with pg.Tracker(logs, run_dir=run, cap=3000) as t:
        text = "\n".join(lines) + "\n"
        for i in range(0, len(text), 37):                       # arbitrary chunks, as a tee receives them
            t.write(text[i:i + 37])
    d = json.loads((logs / "progress" / "c0_A_trans_globaldk_crab_gpu.json").read_text())
    assert d["status"] == "done" and d["accepted"] == 17 and d["live"] and d["memory"].get("rss_gb", 0) > 0
    log = (logs / "progress.log").read_text().splitlines()
    assert any(s.endswith(f"{KEY}  start: 250 particles") for s in log)
    assert any("waiting for half B at check 1" in s for s in log) and any("check 1 (pass 1, step 10)" in s for s in log)
    assert any("pass 1 step 10 (accepted 10)" in s for s in log)               # a status line every 10 accepted steps
    assert log[-1].endswith("done in 10.1 min: K 22, accepted 17")
    readme = (run / "README.md").read_text()
    assert readme.startswith(pg.MARK) and f"| {KEY} | done | 2 | 12, 5 |" in readme
    fig = json.loads((run / "fig-progress_c0_trans_globaldk_crab_gpu.json").read_text())
    assert fig["half A"]["history"]["SFSC"][0] == pytest.approx(20.51)
    assert (run / "fig-progress_c0_trans_globaldk_crab_gpu.png").stat().st_size > 1000


def test_a_readme_not_written_here_is_kept(tmp_path):
    (tmp_path / "README.md").write_text("my notes\n")
    arms = [a.as_dict() for a in pg.parse(pipeline_log())]
    assert pg.write_summary(tmp_path, arms).name == "PROGRESS.md" and (tmp_path / "README.md").read_text() == "my notes\n"


def test_a_failure_is_recorded_and_the_exception_still_raised(tmp_path):
    with pytest.raises(RuntimeError, match="no poses of half B"):
        with pg.Tracker(tmp_path, run_dir=tmp_path) as t:
            for s in pipeline_log(steps=(3,), done=False)[:6]:
                t.line(s)
            raise RuntimeError("Dynamic K: no poses of half B for check 1 after 14400 s")
    d = json.loads((tmp_path / "progress" / "c0_A_trans_globaldk_crab_gpu.json").read_text())
    assert d["status"] == "failed" and "no poses of half B" in d["error"]
    assert "FAILED: Dynamic K: no poses of half B" in (tmp_path / "progress.log").read_text()
    assert "failed; last lines of the error" in (tmp_path / "README.md").read_text()


def test_a_broken_tracker_never_stops_the_run(tmp_path, capsys):
    t = pg.Tracker(tmp_path)
    t._save = lambda: 1 / 0                                     # any error inside the tracker
    for s in pipeline_log()[:5]:
        t.line(s)                                               # reported once on stderr, then ignored
    assert "progress tracker" in capsys.readouterr().err and t._ok is False


def test_external_job_half_logs(tmp_path):
    h = ["[half 1] 1667 particles loaded in 40 s; passes (K 23, Dynamic K between halves every 5 accepted steps, code stream, weight volumes)",
         "[half 1] [ga] objective prepared in 30s (arm os1o1, mask soft, shells 1-23, alpha 0.002)"]
    h += [f"[half 1] [ga] accepted {k}: SFSC {20 + k / 100:.5f}, mean step 0.01 deg, mean shift step 0.003 vox [{60 * k}s]" for k in (1, 2, 3)]
    (tmp_path / "run_half1.out").write_text("\n".join(h + ["[half 1] [kr] waiting for the GPU turn"]) + "\n")
    (tmp_path / "run_half2.out").write_text("\n".join(s.replace("[half 1]", "[half 2]") for s in h + ["[half 1] [done]"]) + "\n")
    arms = pg.load(tmp_path)                                    # no progress files: read from the logs
    assert [(d["key"], d["n"], d["status"], d["accepted"]) for d in arms] == [("half 1", 1667, "waiting", 3), ("half 2", 1667, "done", 3)]
    assert arms[0]["waiting_for"] == "the GPU turn"
    with pg.Tracker(tmp_path / "live", arm="half 1") as t:      # live: the lines carry the arm's prefix
        for s in h:
            t.line(s)
    assert pg.load(tmp_path / "live")[0]["status"] == "running"


def test_external_job_half_logs_new_names(tmp_path):
    """Logs written since 10 Dec 2026 name the halves "half A (RELION half 1)"; Dynamic K's lines begin with [dynamic K]."""
    h = ["[half A (RELION half 1)] 1667 particles loaded in 40 s; passes (K 23, Dynamic K between halves every 5 accepted steps, "
         "code stream, weight volumes)"]
    h += [f"[half A (RELION half 1)] [ga] accepted {k}: SFSC {20 + k / 100:.5f}, mean step 0.01 deg, mean shift step 0.003 vox "
          f"[{60 * k}s]" for k in (1, 2)]
    h += ["[half A (RELION half 1)] [dynamic K] check 1: waiting for half B"]
    (tmp_path / "run_half1.out").write_text("\n".join(h) + "\n")
    (d,) = pg.load(tmp_path)
    assert (d["key"], d["n"], d["status"], d["accepted"]) == ("half A (RELION half 1)", 1667, "waiting", 2)
    a = pg.Arm("x")
    assert a.feed("[dynamic K] K0 from RELION's FSC between halves at the start poses = 20 (last RELION shell 21 of box 90) "
                  "[95s]")[0] == "event" and a.K == 20


def test_eta_rough():
    J = list(np.cumsum(0.01 * 0.8 ** np.arange(40)) + 20.0)    # gains shrink geometrically
    steps, sec = pg.eta(J, [10.0] * 10, stop_rel=1e-6)
    gain = lambda i: 0.01 * 0.8 ** (i - 9) * (1 - 0.8 ** 10) / (1 - 0.8)  # J_i - J_(i-10)
    want = next(i for i in range(40, 400) if gain(i) < 1e-6 * J[-1]) - 39
    assert abs(steps - want) <= 1 and sec == pytest.approx(10.0 * steps)
    assert want >= 4 and pg.eta(J, [10.0] * 10, stop_rel=1e-6, cap=42)[0] == 2
    assert pg.eta(list(20 + 0.01 * np.arange(40)), [10.0]) is None              # gains do not shrink
    assert pg.eta(J[:12], [10.0]) is None                                       # too few gains


def test_sfsc_watch(tmp_path, capsys):
    (tmp_path / "x.log").write_text("\n".join(pipeline_log()) + "\n")
    assert pg.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert KEY in out and "done" in out and "10.1 min" in out
    with pytest.raises(SystemExit, match="unknown option"):
        pg.main([str(tmp_path), "--folow"])


def test_kratchet_lines_parse(tmp_path, monkeypatch):
    """The [dynamic K] lines that Dynamic K prints (K0, a check, waiting for the other half, waiting for the GPU turn) are read
    (the [kr] lines of logs written until 10 Dec 2026: pipeline_log above)."""
    from sfsc_refine.k_selection import kratchet as krm
    from sfsc_refine.objective import gpu as sg
    import test_kratchet as tk
    monkeypatch.setattr(sg, "SHELLS", (1, 2))
    got = []
    kr = tk.ratchet(tmp_path, log=got.append)
    kr.set_initial(10, np.arange(5), np.ones(5), dict(rule="test start"))
    tk.stub(kr, [12])
    kr.where = (1, 5)
    kr.check(np.tile(np.eye(3), (3, 1, 1)), np.zeros((3, 3)))
    monkeypatch.setattr(krm, "WAIT_S", -1)                       # the other half never posts: one wait line, then the error
    with pytest.raises(RuntimeError, match="no poses of half B"):
        kr.k_gold(np.tile(np.eye(3), (3, 1, 1)), np.zeros((3, 3)), tmp_path)
    t1, t2 = krm.GpuTurn(tmp_path / "gpu.turn"), krm.GpuTurn(tmp_path / "gpu.turn", log=got.append)
    t1.acquire()
    th = threading.Thread(target=t2.acquire)
    th.start()
    for _ in range(100):
        if "[dynamic K] waiting for the GPU turn" in got:
            break
        time.sleep(0.05)
    t1.release()
    th.join(10)
    t2.release()
    a = pg.Arm("x")
    kinds = [a.feed(s)[0] for s in got]
    assert kinds.count("event") == 4, got                       # K0, check, waiting for half B, waiting for the GPU turn
    assert a.K == 12 and a.check["K_before"] == 10 and a.status == "waiting" and a.waiting_for == "the GPU turn"


@pytest.mark.parametrize("path, fragment", [
    ("objective/gpu.py", 'log(f"[ga] accepted {k}: SFSC {vn:.5f}, mean step "'),
    ("objective/stream.py", 'log(f"[ga] accepted {k}: SFSC {vn:.5f}, mean step "'),
    ("objective/gpu.py", '+ f" [{time.time() - t0:.0f}s]")'),
    ("objective/stream.py", '+ f" [{time.time() - t0:.0f}s]")'),
    ("objective/gpu.py", 'log(f"[ga] objective prepared in '),
    ("objective/stream.py", 'log(f"[ga] objective prepared in '),
    ("objective/gpu.py", 'log(f"[ga] resumed from the checkpoint: {k} accepted steps'),
    ("objective/stream.py", 'log(f"[ga] resumed from the checkpoint: {k} accepted steps'),
    ("objective/gpu.py", 'log(f"[ga] stop: '), ("objective/stream.py", 'log(f"[ga] stop: '),
    ("objective/gpu.py", 'log(f"[ga] stop cancelled: K rose to {k_update.K}'),
    ("objective/stream.py", 'log(f"[ga] stop cancelled: K rose to {k_update.K}'),
    ("optimise/passes.py", 'log(f"[fast] pass {ps}: K {K}, box {D}, {inf[\'accepted\']} accepted'),
    ("optimise/passes.py", 'log(f"[fast] resumed before pass {first}")'),
    ("pipelines/simulated.py", 'print(f"[{key}] {len(sel)} particles, start {time.strftime(\'%H:%M\')}"'),
    ("pipelines/real_data.py", 'print(f"[{key}] {len(sel)} particles, start {time.strftime(\'%H:%M\')}"'),
    ("pipelines/simulated.py", 'print(f"[{key}] done in {r[\'wall_minutes\']:.1f} min: K {info[\'K_end\']} (from K0 {info[\'K\']}), accepted {info[\'accepted\']}'),
    ("pipelines/real_data.py", 'print(f"[{key}] done in {r[\'wall_minutes\']:.1f} min: K {info[\'K_end\']} (from K0 {info[\'K\']}), accepted {info[\'accepted\']}'),
    ("pipelines/simulated.py", 'print(f"[{key}] done before; skipped"'),
    ("pipelines/real_data.py", 'print(f"[{key}] done before; skipped"'),
    ("relion/external_job.py", 'log(f"[{half_label(h)}] {len(sel)} particles loaded in '),
    ("relion/external_job.py", 'log("[done]")'),
])
def test_the_log_formats_read_are_in_the_source(path, fragment):
    assert fragment in (SRC / path).read_text(), f"{path}: the line progress.RX reads has changed; change progress.RX with it"


def test_k_is_the_final_k_in_logs_from_before_10_dec():
    """Before 10 Dec the done line and every pass line gave the K the half (pass) started with; K comes from the [kr] lines."""
    old = [s.replace(" (from K0 20)", "").replace("K 20 -> 22", "K 20 -> 24").replace("K_new 22", "K_new 24") for s in pipeline_log()]
    (a,) = pg.parse(old)
    assert a.K == 24 and a.Ks == [20, 24]
