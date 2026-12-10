"""The planner (sfsc_refine.plan) on fake machines, and the machine parsers (sfsc_refine.machine) on recorded text. The plans use
the counted memory model (plan.COUNTED) explicitly, so they do not change when a calibration file is added."""
import pytest

from sfsc_refine import machine as mc
from sfsc_refine import plan as pl

M = pl.COUNTED


def fake(total, free, wsl=False, n_gpus=1, ram=256.0, cores=32, name="GPU"):
    gpus = tuple(mc.Gpu(i, name, total, free) for i in range(n_gpus))
    return mc.Machine(gpus=gpus, wsl=wsl, ram_total_gb=ram, ram_available_gb=ram, cores=cores, arch="x86_64")


RTX4070_WSL = fake(11.99, 11.0, wsl=True, ram=62.0, cores=24, name="NVIDIA GeForce RTX 4070 SUPER")
RTX3090 = fake(24.0, 23.5, ram=128.0, cores=32, name="NVIDIA GeForce RTX 3090")
GB300 = fake(277.0, 270.0, ram=880.0, cores=72, name="NVIDIA GB300")
RIBOSOME = pl.Problem(250, 61)                        # a half of the ribosome sets
SIMULATED = pl.Problem(250, 91)                       # a half of a simulated cone set
CHLAMY = pl.Problem(1667, 145, wvol_box=144, host_float32=True)   # a half of the bin-2 Chlamydomonas set (External job)


def test_ribosome():
    p = pl.plan(RTX4070_WSL, RIBOSOME, M)            # 5.9 GiB per half; 0.8 x 11.0 - 2 x 0.5 = 7.8 GiB usable
    assert (p.code, p.halves) == ("gpu", "turns") and p.margin == 0.20
    p = pl.plan(RTX3090, RIBOSOME, M)                # 0.9 x 23.5 - 1.0 = 20.2 GiB: both halves at once
    assert (p.code, p.halves) == ("gpu", "together") and p.margin == 0.10
    assert pl.plan(GB300, RIBOSOME, M).halves == "together"


def test_simulated_streams_on_the_4070():
    p = pl.plan(RTX4070_WSL, SIMULATED, M)           # resident needs 18 GiB per half
    assert (p.code, p.halves, p.sbatch, p.gbatch) == ("stream", "turns", 40, 8)
    assert 0 < p.cache_gb <= 7.8 and p.need_gb_per_half <= 7.8
    assert pl.plan(GB300, SIMULATED, M).code == "gpu"


def test_chlamy_weight_volumes_stream_with_a_large_cache():
    p = pl.plan(GB300, CHLAMY, M)
    assert (p.code, p.halves) == ("stream", "turns")
    assert p.cache_gb > 100 and p.need_gb_per_half <= 0.9 * 270 - 1.0
    assert p.ram_need_gb == pytest.approx(2 * 1667 * (145 ** 3 * 4 + 144 ** 3 * 4) / 2 ** 30, rel=1e-3)


def test_one_half_and_fixed_k():
    p = pl.plan(RTX4070_WSL, pl.Problem(250, 61, together=False), M)
    assert (p.code, p.halves) == ("gpu", "one after the other")


def test_the_budget_setting_and_too_small_a_gpu():
    shared = mc.Machine(gpus=RTX3090.gpus, ram_total_gb=128, ram_available_gb=128, cores=32, gpu_memory_gb=8.0)
    assert shared.gpu_budget_gb() == 8.0
    assert pl.plan(shared, RIBOSOME, M).halves == "turns"        # 0.9 x 8 - 1 = 6.2 GiB: one half at a time
    tiny = fake(1.0, 0.9)
    p = pl.plan(tiny, SIMULATED, M)
    assert p.code is None and "streamed objective" in p.reason[-1]


def test_no_gpu_and_two_gpus():
    p = pl.plan(fake(0, 0, n_gpus=0), RIBOSOME, M)
    assert p.code is None and "no GPU" in p.text()
    p = pl.plan(fake(24.0, 23.5, n_gpus=2), RIBOSOME, M)
    assert p.code == "gpu" and "2 GPUs visible" in p.reason[0]


def test_streamed_footprint_does_not_grow_with_n():
    a = pl.footprint("stream", 100, 61, 8, 40, m=M)
    assert a == pl.footprint("stream", 10000, 61, 8, 40, m=M)
    per_particle = M["GPU_PARTICLE"] * 61 ** 3                            # resident: coefficients and the particle sets
    assert pl.footprint("gpu", 200, 61, m=M) - pl.footprint("gpu", 100, 61, m=M) == pytest.approx(100 * per_particle)


def test_machine_parsers():
    smi = "0, NVIDIA GeForce RTX 4070 SUPER, 12282, 11264, 8.9\n1, NVIDIA GeForce RTX 3090, 24576, 24000, [N/A]\n"
    g = mc.parse_nvidia_smi(smi)
    assert [(x.index, x.name, round(x.total_gb, 2), x.compute_capability) for x in g] == \
        [(0, "NVIDIA GeForce RTX 4070 SUPER", 11.99, "8.9"), (1, "NVIDIA GeForce RTX 3090", 24.0, "")]
    assert [x.name for x in mc.visible(g, {"CUDA_VISIBLE_DEVICES": "1"})] == ["NVIDIA GeForce RTX 3090"]
    assert mc.visible(g, {"CUDA_VISIBLE_DEVICES": ""}) == []
    assert len(mc.visible(g, {})) == 2
    tot, av = mc.parse_meminfo("MemTotal:       65536000 kB\nMemFree:  1000 kB\nMemAvailable:   32768000 kB\n")
    assert (round(tot, 3), round(av, 3)) == (62.5, 31.25)
    assert mc.is_wsl("Linux version 5.15.0-microsoft-standard-WSL2") and not mc.is_wsl("Linux version 6.8.0-149-generic")


def test_cgroup_files(tmp_path):
    assert mc.cgroup_memory_limit(tmp_path) is None and mc.cgroup_cpu_quota(tmp_path) is None
    (tmp_path / "memory.max").write_text("max\n")
    (tmp_path / "cpu.max").write_text("max 100000\n")
    assert mc.cgroup_memory_limit(tmp_path) is None and mc.cgroup_cpu_quota(tmp_path) is None
    (tmp_path / "memory.max").write_text(str(64 * 2 ** 30) + "\n")
    (tmp_path / "cpu.max").write_text("800000 100000\n")
    assert mc.cgroup_memory_limit(tmp_path) == 64.0 and mc.cgroup_cpu_quota(tmp_path) == 8


def test_detect_runs_here():
    m = mc.detect()
    assert m.cores >= 1 and m.ram_total_gb > 0 and isinstance(m.gpus, tuple)
    assert set(mc.as_dict(m)) >= {"gpus", "wsl", "ram_total_gb", "cores", "arch", "relion", "sources"}


def test_detect_without_nvidia_smi_on_wsl2_aarch64(monkeypatch):
    texts = {"/proc/version": "Linux version 5.15.0-microsoft-standard-WSL2", "/proc/meminfo": "MemTotal: 8388608 kB\n"}
    monkeypatch.setattr(mc, "_read", lambda f: texts.get(str(f), ""))
    monkeypatch.setattr(mc, "find_nvidia_smi", lambda: None)
    monkeypatch.setattr(mc.platform, "machine", lambda: "aarch64")
    m = mc.detect()
    assert m.gpus == () and m.sources["gpus"] == "no nvidia-smi" and m.wsl and m.arch == "aarch64" and m.ram_total_gb == 8.0
    assert pl.plan(m, RIBOSOME, M).code is None


def test_detect_reads_nvidia_smi_and_cuda_visible_devices(monkeypatch):
    import subprocess
    out = "0, NVIDIA GeForce RTX 4070 SUPER, 12282, 11264, 8.9\n1, NVIDIA GeForce RTX 3090, 24576, 24000, 8.6\n"
    monkeypatch.setattr(mc, "find_nvidia_smi", lambda: "nvidia-smi")
    monkeypatch.setattr(mc.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=out, stderr=""))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    m = mc.detect()
    assert [g.name for g in m.gpus] == ["NVIDIA GeForce RTX 3090"] and m.sources["gpus"] == "nvidia-smi"


def test_record_writes_the_plan_and_the_choice_and_never_raises(tmp_path, monkeypatch):
    import json
    lines = []
    monkeypatch.setattr(mc, "detect", lambda: RTX3090)
    ch = pl.RunChoice("gpu", False, source="--code=gpu")
    p = pl.record(tmp_path, RIBOSOME, ch, log=lines.append)
    rec = json.loads((tmp_path / "plan.json").read_text())
    assert rec["plan"]["code"] == p.code and rec["problem"]["n"] == 250 and rec["used"]["code"] == "gpu"
    assert lines[0].startswith("[plan] used: objective gpu") and lines[1].startswith("[plan] the planner on this machine now")
    monkeypatch.setattr(mc, "detect", lambda: (_ for _ in ()).throw(RuntimeError("no driver")))
    assert pl.record(tmp_path, RIBOSOME, ch, log=lines.append) is None and "planner failed" in lines[-1]


# ---- one calibration per GPU model (11 Dec 2026) ---------------------------------------------------------------------------
def _cal(folder, name, scale):
    import json
    vals = {k: scale * (v if isinstance(v, float) else 1.0) for k, v in pl.COUNTED.items() if k in pl.FITTED}
    (folder / (pl.gpu_slug(name) + ".json")).write_text(json.dumps(dict(vals, gpu=name, measured_on=f"{name}, test")))


def test_each_gpu_model_has_its_own_calibration_and_others_get_the_most_cautious(tmp_path, monkeypatch):
    monkeypatch.setattr(pl, "CALIBRATION_DIR", str(tmp_path))
    assert pl.model("NVIDIA GeForce RTX 3090")["source"].startswith("counted")            # no files: the counted values
    _cal(tmp_path, "NVIDIA GeForce RTX 3090", 1.2)
    _cal(tmp_path, "NVIDIA GeForce RTX 4070 SUPER", 0.9)
    m90 = pl.model("NVIDIA GeForce RTX 3090")
    assert m90["GPU_PARTICLE"] == pytest.approx(1.2 * 100.0) and "calibrated on this GPU model" in m90["source"]
    assert pl.model("NVIDIA GeForce RTX 4070 SUPER")["GPU_PARTICLE"] == pytest.approx(0.9 * 100.0)
    other = pl.model("NVIDIA GB300")                                                      # not calibrated: the largest values
    assert other["GPU_PARTICLE"] == pytest.approx(1.2 * 100.0) and "no calibration for NVIDIA GB300" in other["source"]
    assert pl.plan(GB300, RIBOSOME).model == other["source"]                              # plan() takes the machine's GPU
    assert pl.gpu_slug("NVIDIA GeForce RTX 4070 SUPER") == "nvidia-geforce-rtx-4070-super"


def test_the_package_has_a_calibration_for_the_rtx_4070_super():
    assert "nvidia-geforce-rtx-4070-super" in pl.calibrations()


# ---- what a half runs with (plan.choose) -----------------------------------------------------------------------------------
def test_a_forced_code_runs_as_before_11_dec():
    for code in ("gpu", "stream"):
        ch = pl.choose(code, RIBOSOME, machine=RTX4070_WSL)
        assert (ch.code, ch.turns, ch.gbatch, ch.sbatch, ch.cache_gb) == (code, False, 8, 40, None)
        assert pl.choose(code, RIBOSOME, turns=True, machine=RTX4070_WSL).turns is True
    from sfsc_refine.objective.settings import RunSettings
    assert vars(RunSettings(**pl.choose("gpu", RIBOSOME).settings())) == vars(RunSettings())   # the defaults exactly
    with pytest.raises(pl.UserError, match="auto, gpu or stream"):
        pl.choose("fast", RIBOSOME)


def test_auto_follows_the_plan_and_the_pair_shares_it(tmp_path):
    pair = tmp_path / "kr_sync_x" / "pair_plan.json"
    a = pl.choose("auto", SIMULATED, pair_file=pair, machine=RTX4070_WSL, by="half A")
    p = pl.plan(RTX4070_WSL, SIMULATED)
    assert (a.code, a.turns, a.gbatch, a.sbatch, a.cache_gb) == (p.code, True, p.gbatch, p.sbatch, p.cache_gb) == \
        ("stream", True, 8, 40, p.cache_gb) and pair.exists()
    busy = fake(11.99, 3.0, wsl=True, name="NVIDIA GeForce RTX 4070 SUPER")   # half A already holds the GPU when B looks
    b = pl.choose("auto", SIMULATED, pair_file=pair, machine=busy, by="half B")
    assert (b.code, b.turns, b.gbatch, b.sbatch, b.cache_gb) == (a.code, a.turns, a.gbatch, a.sbatch, a.cache_gb)
    assert "the pair's plan" in b.source and "half A" in b.source
    assert pl.choose("auto", RIBOSOME, machine=RTX3090).turns is False                   # both halves fit: together
    assert pl.choose("auto", RIBOSOME, turns=True, machine=RTX3090).turns is True        # --gpu-turns still forces turns


def test_a_resumed_half_keeps_its_checkpoints_objective(tmp_path):
    lines = []
    ch = pl.choose("auto", SIMULATED, machine=RTX4070_WSL, checkpoint_code="gpu", log=lines.append)
    assert (ch.code, ch.gbatch, ch.sbatch, ch.cache_gb) == ("gpu", 8, 40, None) and "kept so that it resumes" in lines[0]
    assert pl.choose("auto", SIMULATED, machine=RTX4070_WSL, checkpoint_code="stream").code == "stream"


def test_no_plan_is_an_error_that_says_how_to_force(tmp_path):
    with pytest.raises(pl.UserError, match="give --code=gpu.stream to run anyway"):
        pl.choose("auto", SIMULATED, machine=fake(1.0, 0.9))
    with pytest.raises(pl.UserError, match="no GPU visible"):
        pl.choose("auto", SIMULATED, machine=mc.Machine(gpus=(), ram_total_gb=8, ram_available_gb=8, cores=4))


def test_code_of_checkpoint_reads_the_fingerprints(tmp_path):
    from sfsc_refine.optimise import checkpoint as ck
    from sfsc_refine.optimise import passes as tp
    assert tp.code_of_checkpoint(tmp_path) is None and tp.code_of_checkpoint(tmp_path / "missing") is None
    (tmp_path / "pass1").mkdir()
    ck.save(tmp_path / "pass1" / "ckpt.npz", "sfsc_stream|n7|shells1-13|...", k=1)       # stopped inside pass 1
    assert tp.code_of_checkpoint(tmp_path) == "stream"
    ck.save(tmp_path / "passes_ckpt.npz", "passes_fast|n7|K12|cap3000|...|cropNone|code-gpu", next_pass=2)
    assert tp.code_of_checkpoint(tmp_path) == "gpu"                                      # the passes checkpoint first


def test_the_external_job_plans_its_batches_unless_given(monkeypatch):
    from sfsc_refine.relion import external_job as ej
    ks = ej.settings({})
    ch = ej.run_choice({}, ks, CHLAMY, machine=GB300)
    p = pl.plan(GB300, CHLAMY)
    assert (ch.code, ch.turns, ch.sbatch, ch.gbatch, ch.cache_gb) == ("stream", True, p.sbatch, p.gbatch, p.cache_gb)
    forced = ej.run_choice({"sbatch": "10"}, ks, CHLAMY, machine=GB300)                  # the batches used before 11 Dec 2026
    assert (forced.turns, forced.sbatch, forced.gbatch, forced.cache_gb) == (True, 10, 8, None)
    assert ej.run_choice({"gbatch": "4", "gpu_turns": "0"}, ej.settings({"gpu_turns": "0"}), CHLAMY, machine=GB300).turns is False
    with pytest.raises(pl.UserError, match="give --sbatch and --gbatch"):
        ej.run_choice({}, ks, CHLAMY, machine=fake(1.0, 0.9))


@pytest.mark.parametrize("pipeline", ["real_data", "simulated"])
def test_a_half_runs_with_its_choice(pipeline, tmp_path, monkeypatch):
    """The run follows its plan: pipelines.<pipeline>.run_half hands optimise.passes.passes the choice's objective and batches."""
    import importlib
    import numpy as np
    from sfsc_refine.optimise import passes as tp
    mod = importlib.import_module(f"sfsc_refine.pipelines.{pipeline}")
    seen = {}

    def fake_passes(P, mask, R0, tau0, outdir, K, *, code, settings=None, **kw):
        seen.update(code=code, settings=settings)
        info = [dict(accepted=1, evaluations=2, J_start=0.0, J_end=1.0)]
        return R0, np.zeros((len(R0), 3)), info
    monkeypatch.setattr(tp, "passes", fake_passes)

    class Ratchet:
        K = 9
    ch = pl.RunChoice("stream", True, gbatch=2, sbatch=15, cache_gb=0.5, source="test")
    R0 = np.tile(np.eye(3), (3, 1, 1))
    if pipeline == "real_data":
        _, info = mod.run_half(np.zeros((3, 5, 5, 5)), None, R0, tmp_path, 10, Ratchet(), None, half_angle=66.0, choice=ch)
        assert seen["settings"].half_angle == 66.0
    else:
        _, info = mod.run_half(np.zeros((3, 5, 5, 5)), None, R0, np.zeros((3, 3)), tmp_path, 10, {}, Ratchet(), choice=ch)
    s = seen["settings"]
    assert seen["code"] == "stream" and (s.gbatch, s.sbatch, s.cache_gb) == (2, 15, 0.5)
    assert info["run_choice"]["code"] == "stream" and "objective.stream" in info["code"]
