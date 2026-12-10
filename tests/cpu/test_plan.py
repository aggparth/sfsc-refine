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
    assert mc.is_wsl("Linux version 5.15.167.4-microsoft-standard-WSL2") and not mc.is_wsl("Linux version 6.8.0-149-generic")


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
    texts = {"/proc/version": "Linux version 5.15.167.4-microsoft-standard-WSL2", "/proc/meminfo": "MemTotal: 8388608 kB\n"}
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


def test_record_writes_the_plan_and_never_raises(tmp_path, monkeypatch):
    import json
    lines = []
    monkeypatch.setattr(mc, "detect", lambda: RTX3090)
    p = pl.record(tmp_path, RIBOSOME, log=lines.append)
    rec = json.loads((tmp_path / "plan.json").read_text())
    assert rec["advisory"] is True and rec["plan"]["code"] == p.code and rec["problem"]["n"] == 250
    assert lines and lines[0].startswith("[plan] advisory")
    monkeypatch.setattr(mc, "detect", lambda: (_ for _ in ()).throw(RuntimeError("no driver")))
    assert pl.record(tmp_path, RIBOSOME, log=lines.append) is None and "planner failed" in lines[-1]
