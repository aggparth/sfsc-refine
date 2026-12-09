#!/usr/bin/env python3
"""Run-folder naming, the log tee and the code fingerprint.

Provided:
  run_folder_name(variants, label=None, when=None)   name of a run folder: Run_<what>_<YYYY-MM-DD>_<hour><am|pm>
  RESULTS_HOME, LOGS_HOME                            run-folder lookup of utils.paths (results/ and logs/)
  _Tee                                               writes a stream to several files at once (log file and console)
  code_fingerprint(at_commit=None)                   hash of the modules whose content determines a run's numbers
  NUMERICS_FILES                                     those modules, as paths inside the package

What a seed fixes: the RNG *stream*, not the realised random numbers across settings. A setting that changes the number of
accepted or rejected steps consumes a different number of draws, so the shell sequences agree up to the first divergence and
are unrelated after it. One seed therefore cannot separate a setting's effect from trajectory luck (in the research record,
pose recovery ranged from 1.2% to 38.4% across seeds at identical settings); settings are compared over several seeds, as a
distribution.

Was: benchmark.py.
"""
import subprocess
import hashlib
import sys
import time


sys.stdout.reconfigure(line_buffering=True)


from sfsc_refine import config
# Run folders: results/<YYYY-Mon-DD>/<name>/ and logs/<YYYY-Mon-DD>/<name>/ (see utils.paths).
# RESULTS_HOME / name finds an existing run in either layout, or gives where a new one goes.
from sfsc_refine.utils import paths as _runs
RESULTS_HOME = _runs.RESULTS_HOME
LOGS_HOME = _runs.LOGS_HOME


def run_folder_name(variants, label=None, when=None):
    """A name that says what the run contains, then the timestamp.

    Examples
        Run_baseline+init15_2026-09-19_11am
        Run_magnitude-series_2026-09-19_3pm      (explicit label)
        Run_7variants_2026-09-19_11am            (more than three variants)
    """
    when = when or time.localtime()
    # %I is zero-padded, so strip the leading zero: 3pm, not 03pm.
    stamp = (time.strftime("%Y-%m-%d_", when)
             + time.strftime("%I%p", when).lstrip("0").lower())
    if label:
        what = label
    elif len(variants) <= 3:
        what = "+".join(variants)
    else:
        what = f"{len(variants)}variants"
    return f"Run_{what}_{stamp}"


class _Tee:
    """Write output to every stream given (for example a cell's own log and the console), flushing after each write."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for st in self.streams:
            st.write(data)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


# Files whose CONTENT changes the numbers a run produces.  The fingerprint is a
# hash of these, not the commit id, because a commit that only edits notes, a
# report, or a run's settings leaves every result bit-identical.
# Orchestration and analysis files are excluded deliberately: a run's settings
# are recorded separately in its provenance.json.
NUMERICS_FILES = [
    "objective/sfsc_sums.py",
    "geometry/rotation.py",
    "optimise/so3.py",
    "optimise/transport.py",
    "io/datasets.py",
    "io/particles.py",
    "io/mrc.py",
]


def code_fingerprint(at_commit=None):
    """Hash of the modules that determine a run's numbers (NUMERICS_FILES).

    With `at_commit`, reads those files out of that commit instead of the working tree, so cells recorded at an
    earlier commit can be fingerprinted on the same footing. Returns None if a file is missing at that commit.
    """
    h = hashlib.sha256()
    for name in NUMERICS_FILES:
        h.update(name.encode())
        if at_commit:
            out = subprocess.run(["git", "show", f"{at_commit}:src/sfsc_refine/{name}"],
                                 cwd=config.REPO_ROOT, capture_output=True)
            if out.returncode != 0:
                return None
            h.update(out.stdout)
        else:
            h.update((config.PACKAGE_ROOT / name).read_bytes())
    return h.hexdigest()[:16]
