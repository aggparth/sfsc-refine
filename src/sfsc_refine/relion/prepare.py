#!/usr/bin/env python3
"""Prepare a real-data RELION run for the RELION machine without running it.

`pipelines.real_baselines.run_relion` writes its inputs into <run>/<set>/relion_work (parts/, masks/ or wedge.mrc,
particles.star, ref.mrc) and would then run RELION locally. This module calls it with `launch` = a function that writes the exact
command to command.txt instead of running it, and then hashes the inputs (SHA256SUMS). (Until 11 Dec 2026 it replaced
subprocess.run for the whole process, so the git calls that record the commit failed quietly: RELION arm config.json files
written by it have commit null, and a command.txt with a git command was left in the package folder.) The folder is copied to the
RELION machine (settings `relion_host` and `relion_runs`), run there, and its run/ folder copied back; then
`python -m sfsc_refine.pipelines.real_baselines --resume=RUN --set=SET --method=relion` reads the converged run (`run_relion`
does not relaunch RELION when run/run_data.star exists). Works for any set `pipelines.real_baselines.frame` knows.

    python -m sfsc_refine.relion.prepare --resume=RUN --set=SET [--mpi=3 --threads=16]
        [--relion-set=sym:O,particle_diameter:180,...] [--start=FILE (the first reference; default the plain average)]

--start is a file relative to the set's folder or an absolute path; --relion-set overrides RELION flags of
`relion.baseline.DEFAULTS`.
"""
import hashlib
import sys
from pathlib import Path
from sfsc_refine.utils.errors import UserError, program


class Prepared(Exception):
    pass


from sfsc_refine.utils.cli import Options                       # noqa: E402

# every option main reads (tests/cpu/test_cli.py checks this); anything else stops the program
OPTIONS = Options(values=("resume", "set", "start", "mpi", "threads", "relion-set"),
                  prog="sfsc-relion-prepare")


@program
def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    OPTIONS.check()                           # stops on an unknown or malformed option
    import os
    from sfsc_refine.utils import provenance as provenance
    from sfsc_refine.utils import paths as runs
    from sfsc_refine.pipelines import real_baselines as rb
    args = dict(a.lstrip("-").split("=", 1) for a in sys.argv[1:] if "=" in a)
    provenance.require_clean_tree(False)
    out = runs.RESULTS_HOME / args["resume"]
    name = args["set"]
    d = Path(out) / name / "relion_work"

    def write_command(cmd, cwd=None, **kw):
        (Path(cwd) / "command.txt").write_text(" ".join(cmd) + "\n")
        raise Prepared(" ".join(cmd))
    if "start" in args:                         # --start=FILE: first reference (relative to the set folder or absolute)
        import os
        from sfsc_refine.pipelines import real_data as ra
        rb.START_MAP = args["start"] if os.path.isabs(args["start"]) else os.path.join(ra.SETS[name], args["start"])
        if not os.path.exists(rb.START_MAP):
            raise UserError(f"start map missing: {rb.START_MAP} (--start)")
    try:
        rb.run_relion(name, Path(out), int(args.get("mpi", 3)), int(args.get("threads", 16)), None, None,
                      overrides=rb.relion_overrides(args.get("relion-set")),      # e.g. --relion-set=sym:O,particle_diameter:180
                      launch=write_command)
    except Prepared as e:
        print(f"prepared {d}; command: {e}", flush=True)
    files = sorted(f for f in d.rglob("*") if f.is_file() and f.name not in ("SHA256SUMS", "relion.log", "command.txt")
                   and f.relative_to(d).parts[0] != "run")
    (d / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(d).as_posix()}\n" for f in files))
    print(f"{len(files)} input files hashed -> {d / 'SHA256SUMS'}", flush=True)


if __name__ == "__main__":
    main()
