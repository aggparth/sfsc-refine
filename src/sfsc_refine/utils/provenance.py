#!/usr/bin/env python3
"""Capture how a result was produced, automatically, alongside the result.

For every result the way it was produced is kept. That is only reliable if it happens without anyone remembering to do it, so
every driver calls `capture()` or `write()` and stores the record next to its results (provenance.json).

The record holds: the git commit and whether the tree was clean (with the uncommitted diff if it was not), the exact versions
of every external program and library involved, the GPU and driver, the host, the timestamp, and the full command line.
`require_clean_tree` refuses to continue from a dirty working tree unless told otherwise.

    python -m sfsc_refine.utils.provenance      # print the record for the current state as JSON

Was: provenance.py.
"""
import json
import os
import platform
import subprocess
import sys
import time
from sfsc_refine import config

REPO = str(config.REPO_ROOT)


def _sh(cmd, cwd=REPO):
    try:
        return subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True,
                              text=True, timeout=30).stdout.strip()
    except Exception as e:
        return f"<unavailable: {e}>"


def git_state():
    commit = _sh("git rev-parse HEAD")
    dirty = _sh("git status --porcelain")
    return {
        "commit": commit,
        "branch": _sh("git rev-parse --abbrev-ref HEAD"),
        "clean": dirty == "",
        # If the tree was dirty the commit alone does NOT identify the code that
        # ran, so the uncommitted diff is stored verbatim rather than just noted.
        "uncommitted_files": dirty.splitlines() if dirty else [],
        "uncommitted_diff": _sh("git diff HEAD") if dirty else "",
    }


def versions():
    v = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "scipy", "cupy", "mrcfile", "joblib", "matplotlib", "torch"):
        try:
            m = __import__(mod)
            v[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            v[mod] = None
    try:
        import cupy as cp
        v["cuda_runtime"] = cp.cuda.runtime.runtimeGetVersion()
    except Exception:
        v["cuda_runtime"] = None
    v["nvidia_smi"] = _sh("nvidia-smi --query-gpu=name,driver_version,memory.total "
                          "--format=csv,noheader")
    return v


def capture(extra=None):
    rec = {
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": platform.node(),
        "command": " ".join([sys.executable] + sys.argv),
        "cwd": os.getcwd(),
        "git": git_state(),
        "versions": versions(),
    }
    if extra:
        rec["context"] = extra
    return rec


def write(path, extra=None):
    rec = capture(extra)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(rec, f, indent=2)
    return rec


def require_clean_tree(allow_dirty=False):
    """A result produced from uncommitted code cannot be reproduced from the
    repository. Refuse by default; with allow_dirty=True the uncommitted diff is recorded in the provenance record instead."""
    g = git_state()
    if not g["clean"] and not allow_dirty:
        raise SystemExit(
            "Working tree is not clean, so results would not be reproducible from\n"
            "the repository. Commit first, or pass --allow-dirty (the full diff is\n"
            "then stored in the provenance record).\n\nUncommitted:\n  "
            + "\n  ".join(g["uncommitted_files"]))
    return g


if __name__ == "__main__":
    print(json.dumps(capture(), indent=2))
