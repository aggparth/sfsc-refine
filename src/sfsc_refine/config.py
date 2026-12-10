"""Machine-specific settings: data folders, external programs and the RELION machine.

Nothing machine-specific is written in the code. Each setting is read, first match wins, from

1. the environment variable ``SFSC_<NAME>`` (for example ``SFSC_EMAN2_BIN``);
2. the ``[sfsc]`` section of an INI file: the file named by ``SFSC_CONFIG``, otherwise
   ``config/paths.local.ini`` in the repository (not tracked by git);
3. the default in ``LOCAL_PATHS`` or ``TEXT`` below.

``config/paths.example.ini`` lists every setting with a description.

Two kinds of setting:

* ``LOCAL_PATHS`` are paths on this machine. ``~`` and ``$VARS`` are expanded, and a relative
  path is taken relative to the repository root.
* ``TEXT`` values are used as given. The RELION paths among them are paths on the RELION
  machine, relative to the home folder there, so they are not expanded here.

A setting with no default is ``None`` until it is set. Code that needs one calls
``require(name)``, which stops with a message naming the setting, so a missing program is
reported before any work starts instead of being looked up somewhere else on ``PATH``.
"""
import configparser
import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parents[1]
DEFAULT_FILE = REPO_ROOT / "config" / "paths.local.ini"
SECTION = "sfsc"

LOCAL_PATHS = {
    "data": "DATA",                                      # data sets prepared by data_prep/ (and the shared wedge mask)
    "results": "results",                                # run folders: results/<YYYY-Mon-DD>/<run>/
    "logs": "logs",                                      # their logs, same layout
    "source_data": "DATA/source",                        # data sets as received: simulated sets, 1000_Masks/, GroEL/, ...
    "ribosome_1400_source": "DATA/source/ribosome_1400",     # wedge_mask.mrc, top_1400_particles_mrc/
    "ribosome_pytom_source": "DATA/source/ribosome_pytom",   # 3-ParticleList.xml, scores.npy
    "eman2_bin": None,                                   # bin/ of the EMAN2 environment (its python and e2*.py)
    "pytom_bin": None,                                   # bin/ of the pytom-match-pick environment
    "relion5py_bin": None,                               # bin/ of the environment with RELION 5's Python tools
    "relion_bin": None,                                  # folder of RELION's programs run here (relion.runner; unset: PATH)
    "chlamy_project": None,                              # the local RELION project folder of the Chlamydomonas set
    "datasets_file": None,                               # a JSON file of more data sets (the format of sfsc_refine/datasets.json)
}
TEXT = {
    "relion_host": None,                                 # user@host of the RELION machine (ssh, key login)
    "relion_runs": "relion/runs",                        # run folders on the RELION machine, relative to its home
    "relion_env": "/dev/null",                           # file sourced there before RELION runs (PATH, threads)
    "relion_local_runs": "relion_local/runs",            # run folders when RELION runs on this machine, relative to home
    "chlamy_relion_run": None,                           # the Chlamydomonas run folder on the RELION machine
    "relion_score_local": "0",                           # 1: relion.score runs RELION on this machine even with relion_host set
    "stream_cache_gb": "0",                              # GiB of particle coefficients objective.stream keeps on the GPU (0: none)
    "njobs": None,                                       # CPU threads of the rotation pools (unset: each caller's own number)
    "gpu_memory_gb": None,                               # GiB of each GPU this project may use (unset: the free memory)
    "ram_gb": None,                                      # GiB of host memory it may use (unset: the available memory)
    "cores": None,                                       # CPU cores it may use (unset: as detected)
    "partner_timeout_min": "15",                         # minutes without a heartbeat before a half stops (k_selection.pair)
    "relion_mpi": None,                                  # MPI processes for relion_reconstruct in K checks (unset or 1: none)
    "day_folder": "{yyyy}-{Mon}-{dd}",                   # folder names (naming.py): the day folder of results/ and logs/,
    "run_folder": "Run_{label}_{yyyy}-{mm}-{dd}_{hour}",  # a run folder,
    "arm_folder": "{unit}/{half}/{method}",              # an arm folder inside a run
}
# Earlier names of settings, still read (with a message): environment variable -> setting.
OLD_ENV = {"RELION_SCORE_LOCAL": "relion_score_local"}
NAMES = tuple(LOCAL_PATHS) + tuple(TEXT)


def config_file():
    """The INI file in use (it need not exist)."""
    return Path(os.environ.get("SFSC_CONFIG") or DEFAULT_FILE)


def _from_file():
    f = config_file()
    if not f.exists():
        return {}
    p = configparser.ConfigParser(interpolation=None)
    p.read(f)
    if not p.has_section(SECTION):
        return {}
    unknown = set(p[SECTION]) - set(NAMES)
    if unknown:
        raise SystemExit(f"{f}: unknown setting(s) {sorted(unknown)}; known: {list(NAMES)}")
    return dict(p[SECTION])


def get(name):
    """The value of a setting, or None if it has no value."""
    if name not in NAMES:
        raise KeyError(f"unknown setting {name!r}; known: {list(NAMES)}")
    raw = os.environ.get("SFSC_" + name.upper())
    if raw is None:
        old = [k for k, v in OLD_ENV.items() if v == name and os.environ.get(k) is not None]
        if old:
            import sys
            print(f"[config] {old[0]} is read as SFSC_{name.upper()} (its new name)", file=sys.stderr)
            raw = os.environ[old[0]]
    if raw is None:
        raw = _from_file().get(name)
    if raw is None or raw.strip() == "":
        raw = LOCAL_PATHS[name] if name in LOCAL_PATHS else TEXT[name]
    if raw is None:
        return None
    raw = raw.strip()
    if name in TEXT:
        return raw
    p = Path(os.path.expandvars(os.path.expanduser(raw)))
    return str(p if p.is_absolute() else REPO_ROOT / p)


def path(name):
    """A local path setting as a Path (None if it has no value)."""
    v = get(name)
    return None if v is None else Path(v)


def require(*names):
    """Stop with a clear message if any of these settings has no value."""
    missing = [n for n in names if get(n) is None]
    if missing:
        raise SystemExit("setting(s) not set: " + ", ".join(missing) + ". Set the environment variable(s) "
                         + ", ".join("SFSC_" + n.upper() for n in missing) + f", or add them to the [{SECTION}] section of "
                         f"{config_file()} (see config/paths.example.ini).")
    return get(names[0]) if len(names) == 1 else [get(n) for n in names]


def package_file(file):
    """A module's path inside the package, e.g. 'pipelines/simulated.py' (as provenance records name files)."""
    return Path(file).resolve().relative_to(PACKAGE_ROOT).as_posix()


def show():
    """Every setting, its value and where the value came from."""
    from_file = _from_file()
    rows = []
    for n in NAMES:
        src = ("environment" if os.environ.get("SFSC_" + n.upper()) is not None
               else str(config_file()) if from_file.get(n, "").strip() else "default")
        rows.append((n, get(n), src))
    return rows


if __name__ == "__main__":
    print(f"repository: {REPO_ROOT}\nconfig file: {config_file()} ({'found' if config_file().exists() else 'not found'})")
    for n, v, src in show():
        print(f"  {n:22s} {v if v is not None else '(not set)'}   [{src}]")
