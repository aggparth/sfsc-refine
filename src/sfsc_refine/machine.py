"""The machine a run is on, detected once per run: GPUs, host memory, CPU cores, architecture and the RELION programs.

  GPUs      `nvidia-smi --query-gpu` (index, name, total and free memory, compute capability); none when the program is
            missing or lists no device (CUDA_VISIBLE_DEVICES is respected: only the visible devices, renumbered from 0).
  WSL2      /proc/version names Microsoft: the Windows driver can move GPU memory to host memory without an error when a
            process asks for more than the card has (much slower, no failure), so the planner keeps a larger margin there.
  memory    /proc/meminfo (MemTotal, MemAvailable) and the cgroup limit (v2 memory.max, v1 memory.limit_in_bytes) if any.
  cores     the CPUs this process may run on (sched_getaffinity), capped by a cgroup CPU quota (v2 cpu.max) if any.
  RELION    the paths of relion_reconstruct, relion_postprocess, relion_mask_create and mpirun on PATH (None if missing).

Overrides (settings, `config`): gpu_memory_gb (GiB of each GPU this project may use; empty: the free memory at detection),
ram_gb (GiB of host memory it may use; empty: the available memory, within the cgroup limit), cores (empty: as detected).
Every value and where it came from is in `as_dict`, which pipelines write into the run folder with the plan.

  detect()                      the Machine of this process
  parse_nvidia_smi, parse_meminfo, is_wsl, cgroup_memory_limit, cgroup_cpu_quota   the parsers, testable on recorded text
"""
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field

GIB = 2 ** 30
NVIDIA_SMI_QUERY = "index,name,memory.total,memory.free,compute_cap"


@dataclass(frozen=True)
class Gpu:
    index: int
    name: str
    total_gb: float                 # GiB
    free_gb: float                  # GiB, at detection
    compute_capability: str = ""


@dataclass(frozen=True)
class Machine:
    gpus: tuple = ()
    wsl: bool = False
    ram_total_gb: float = 0.0
    ram_available_gb: float = 0.0
    ram_limit_gb: float = None      # cgroup limit, if any
    cores: int = 1
    arch: str = ""
    relion: dict = field(default_factory=dict)
    gpu_memory_gb: float = None     # the setting, if given: GiB of each GPU this project may use
    ram_gb: float = None            # the setting, if given
    sources: dict = field(default_factory=dict)

    def gpu_budget_gb(self, i=0):
        """GiB of GPU i this project may use: the setting gpu_memory_gb if given (never above the card), else the free memory."""
        g = self.gpus[i]
        return min(self.gpu_memory_gb, g.total_gb) if self.gpu_memory_gb is not None else g.free_gb

    def ram_budget_gb(self):
        """GiB of host memory this project may use: the setting ram_gb if given, else the available memory within the cgroup
        limit."""
        if self.ram_gb is not None:
            return self.ram_gb
        return self.ram_available_gb if self.ram_limit_gb is None else min(self.ram_available_gb, self.ram_limit_gb)


def parse_nvidia_smi(text):
    """Gpus from `nvidia-smi --query-gpu=index,name,memory.total,memory.free,compute_cap --format=csv,noheader,nounits` (MiB);
    a missing compute_cap column (older drivers) is left empty."""
    out = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        cc = parts[4] if len(parts) > 4 and parts[4] not in ("[N/A]", "N/A") else ""
        out.append(Gpu(int(parts[0]), parts[1], float(parts[2]) / 1024, float(parts[3]) / 1024, cc))
    return out


def visible(gpus, env=None):
    """The devices CUDA_VISIBLE_DEVICES leaves visible (by index), renumbered from 0 in that order; all when it is unset."""
    v = (os.environ if env is None else env).get("CUDA_VISIBLE_DEVICES")
    if v is None:
        return list(gpus)
    by = {g.index: g for g in gpus}
    keep = [by[int(x)] for x in v.split(",") if x.strip().isdigit() and int(x) in by]
    return [Gpu(i, g.name, g.total_gb, g.free_gb, g.compute_capability) for i, g in enumerate(keep)]


def parse_meminfo(text):
    """(MemTotal, MemAvailable) in GiB from /proc/meminfo."""
    kv = {}
    for line in text.splitlines():
        k, _, v = line.partition(":")
        if v.strip():
            kv[k.strip()] = float(v.split()[0]) * 1024 / GIB      # kB
    return kv.get("MemTotal", 0.0), kv.get("MemAvailable", kv.get("MemFree", 0.0))


def is_wsl(version_text):
    return "microsoft" in version_text.lower()


def cgroup_memory_limit(root="/sys/fs/cgroup"):
    """The cgroup memory limit in GiB, or None (no limit, or not readable)."""
    for f in ("memory.max", "memory/memory.limit_in_bytes"):
        try:
            v = open(os.path.join(root, f)).read().strip()
        except OSError:
            continue
        if v and v != "max" and v.isdigit() and int(v) < 2 ** 60:
            return int(v) / GIB
    return None


def cgroup_cpu_quota(root="/sys/fs/cgroup"):
    """CPUs allowed by a cgroup v2 quota (cpu.max "quota period"), or None."""
    try:
        q, p = open(os.path.join(root, "cpu.max")).read().split()[:2]
    except (OSError, ValueError):
        return None
    return None if q == "max" else max(1, int(int(q) // int(p)))


WSL_NVIDIA_SMI = "/usr/lib/wsl/lib/nvidia-smi"


def _read(f):
    try:
        return open(f).read()
    except OSError:
        return ""


def _setting(name):
    from sfsc_refine import config
    v = config.get(name)
    return None if v in (None, "") else float(v)


def find_nvidia_smi():
    """nvidia-smi on the PATH, else WSL2's copy (/usr/lib/wsl/lib, not always on the PATH), else None."""
    smi = shutil.which("nvidia-smi")
    if smi is None and os.path.exists(WSL_NVIDIA_SMI):
        smi = WSL_NVIDIA_SMI
    return smi


def detect():
    """The Machine of this process (module docstring)."""
    sources = {}
    gpus = []
    smi = find_nvidia_smi()
    if smi:
        try:
            r = subprocess.run([smi, f"--query-gpu={NVIDIA_SMI_QUERY}", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=30)
            if r.returncode != 0:          # an older driver without compute_cap: ask again without it
                r = subprocess.run([smi, "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=30)
            gpus = visible(parse_nvidia_smi(r.stdout))
            sources["gpus"] = "nvidia-smi"
        except (OSError, subprocess.SubprocessError):
            sources["gpus"] = "nvidia-smi failed"
    else:
        sources["gpus"] = "no nvidia-smi"
    total, avail = parse_meminfo(_read("/proc/meminfo"))
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:
        cores = os.cpu_count() or 1
    quota = cgroup_cpu_quota()
    cores = min(cores, quota) if quota else cores
    cores_set = _setting("cores")
    if cores_set is not None:
        cores, sources["cores"] = int(cores_set), "setting cores"
    relion = {p: shutil.which(p) for p in ("relion_reconstruct", "relion_postprocess", "relion_mask_create", "mpirun")}
    gm, rg = _setting("gpu_memory_gb"), _setting("ram_gb")
    if gm is not None:
        sources["gpu_memory_gb"] = "setting gpu_memory_gb"
    if rg is not None:
        sources["ram_gb"] = "setting ram_gb"
    return Machine(gpus=tuple(gpus), wsl=is_wsl(_read("/proc/version")), ram_total_gb=total, ram_available_gb=avail,
                   ram_limit_gb=cgroup_memory_limit(), cores=int(cores), arch=platform.machine(), relion=relion,
                   gpu_memory_gb=gm, ram_gb=rg, sources=sources)


def as_dict(m):
    d = asdict(m)
    d["gpus"] = [asdict(g) if not isinstance(g, dict) else g for g in m.gpus]
    return d


if __name__ == "__main__":
    import json
    print(json.dumps(as_dict(detect()), indent=1))
