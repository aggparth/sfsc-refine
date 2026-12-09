#!/usr/bin/env python3
"""Where run outputs live, and how to find them: run-folder naming, lookup and the results index.

Layout:

    results/<YYYY-Mon-DD>/<run>/          e.g. results/2026-Oct-18/Run_fm-phase2_2026-10-18_6pm/
    logs/<YYYY-Mon-DD>/<run>/

An older layout, results/<YYYY-Mon-DD>/<kind>/<run>/ (and the same under logs/), is still found by the lookup.
<YYYY-Mon-DD> is the day the run was started, with the month as a three-letter English code (a month in letters cannot be
read as a day). <kind> is what the run is (KINDS), taken from its label through KIND_OF_LABEL.

Run folders are named Run_<label>_<YYYY-MM-DD>_<hour><am|pm>[_b] (numeric date; unique across days, so a run is identified by
its name alone). `RESULTS_HOME / name` and `LOGS_HOME / name` return the existing folder of that name, otherwise where a new
run of that name goes (the date in its name, the date folder of its label's kind). A label must be registered in
KIND_OF_LABEL; an unknown label is refused rather than guessed.

Provided: `parse` (split a run name into label and date), `kind_for`, `date_folder`, `Home`, `RESULTS_HOME`, `LOGS_HOME`,
`glob_runs` (run folders matching a shell pattern) and `results_index` (writes results/INDEX.md: every run by day, newest
first, with its title, summary file, figures and commit; called at the end of every run).

Command line:

    python -m sfsc_refine.utils.paths results-index    # write results/INDEX.md and print its path

Was: runs.py.
"""
import json
import re
import sys
from sfsc_refine import config

RESULTS = config.path("results")
LOGS = config.path("logs")
LEGACY = "Benchmark"
KINDS = ("benchmark", "checks", "analysis", "validation", "data")
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

# What each run label is.  benchmark: optimiser runs that produce poses (single runs and
# gold-standard halves); checks: tests of the objective; analysis: computed afterwards from existing runs;
# validation: gradient checks and preconditions; data: data-set and mask checks.
# A new label must be added here; an unknown label is refused rather than guessed.
KIND_OF_LABEL = {
    "full-sweep": "benchmark", "check5": "benchmark", "task2-analytical-fixed": "benchmark",
    "goldstandard-fsc": "benchmark", "goldstandard-analytical-fixed": "benchmark", "schedule-task2": "benchmark",
    "task3b-truth-drift": "benchmark", "schedule-batch1-tail": "benchmark",
    "check1": "checks", "check2": "checks", "check3": "checks", "check3-convention": "checks",
    "check3-convention-followup": "checks", "check4-o1-check2": "checks", "check4-os2o3": "checks",
    "check-interp": "checks", "check-mask": "checks", "checks-posthoc": "checks", "schedule-checks": "checks",
    "task3a-truth-local": "checks", "task3c-noise-control": "checks", "task4-landscape": "checks",
    "task3c-phase-null": "analysis", "pose-check-loo": "validation", "schedule-batch1-finish": "benchmark",
    "template-pose-check": "validation", "template-pose-check-b4b": "validation", "synth-pose-calibration": "validation", "groel-missing-fraction": "data",
    "true-poses-v2": "validation", "rescore-40deg": "analysis", "check5-40deg-v2": "benchmark", "schedule-s56": "benchmark",
    "align-fine-check": "validation", "c1-shell-cutoff": "benchmark", "schedule-batch2": "benchmark",
    "c2-heldout": "benchmark", "schedule-batch2-c2": "benchmark",
    "c1b-cutoff-datadriven": "benchmark",
    "true-poses-lowsnr": "validation", "s62-cutoff-scaling": "benchmark", "schedule-s62": "benchmark",
    "s62-eman2-baseline": "benchmark", "eman2-box-check": "validation",
    "fsc-identity": "analysis", "objective-agreement": "analysis", "recovery-definitions": "analysis",
    "run-outcomes": "analysis", "compare-10deg-eman2": "analysis", "compare-10deg-cluster-fsc": "analysis",
    "five-cluster-true-poses": "validation", "five-cluster-align": "benchmark", "five-cluster-score": "analysis", "schedule-five-cluster": "benchmark", "c6-weight-test": "analysis", "five-cluster-flip-check": "analysis", "five-cluster-sym-rescore": "analysis", "c6-expectation": "analysis", "review-changes-tests": "validation", "review-changes": "benchmark", "review-changes-eman2": "analysis", "fm-phase0-tests": "validation", "fm-phase0-baseline": "validation", "fm-phase1-diag": "analysis", "fm-phase1-drift": "benchmark", "fm-a01-step0": "validation", "fm-phase2-tests": "validation", "fm-update-package": "analysis", "cone-mask-check": "data", "fm-a02-tests": "validation", "fm-a02-impl-tests": "validation", "job-queue": "benchmark", "schedule-oct18": "benchmark", "schedule-task3": "benchmark", "task3-table": "analysis", "crop-check": "analysis", "coverage-check": "analysis", "schedule-task4": "benchmark", "relion-align": "benchmark", "relion-tests": "validation", "trans-tests": "validation", "trans-data-check": "data", "trans-align": "benchmark", "truth-fsc-rescore": "analysis", "fm-gate2": "analysis", "fm-stage-errors": "analysis", "fm-stage-truth-fsc": "analysis", "fm-stage-signals": "analysis", "fm-shell-scores": "analysis", "fm-five-cluster-stages": "analysis", "fm-axis-errors": "analysis", "merge-c1c2-tests": "validation", "fm-particle-offsets": "analysis", "ckpt-tests": "validation", "fm-phase2": "benchmark", "schedule-fm-phase2": "benchmark", "fm-snr-scale": "analysis", "five-cluster-final-maps": "analysis", "five-cluster-half-maps": "analysis", "five-cluster-unmasked-fsc": "analysis", "task4-unmasked-fsc": "analysis", "s98-objective-at-truth": "analysis", "s99-pose-groups": "analysis", "s84b-split-flag": "analysis", "s101-restarts": "benchmark", "fm-trans-align": "benchmark", "schedule-fm-trans": "benchmark", "fm-trans-fork": "benchmark", "schedule-fm-fork": "benchmark", "schedule-phase1": "benchmark", "groel-ft-mask": "analysis", "eman2-transfer-check": "analysis", "eman2-iter-fsc": "analysis", "relion-iter-fsc": "analysis", "trigger-test": "validation", "real-data-check": "data", "ribosome-prep": "data", "groel-mask-fit": "analysis", "groel-label-check": "analysis", "groel-prep": "data", "mask-slices": "analysis", "real-baselines": "benchmark", "real-align": "benchmark", "real-score": "analysis", "real-score-merge": "analysis", "groel-start-check": "analysis", "groel-pass-check": "analysis", "ribo-e2start-figure": "analysis", "results-summary": "analysis", "pose-error-p1": "validation", "pose-error-p23": "analysis", "pose-error-p4": "analysis", "pose-error-p4-diag": "analysis", "ribo-full-eman2": "benchmark", "ribosome-full-prep": "data", "ribosome-1400-check": "data", "ribosome-1400-prep": "data", "pose-error-item9": "analysis", "schedule-nov8": "benchmark", "pose-error-report": "analysis", "task4-final-maps": "analysis", "five-cluster-phase-randomise": "analysis", "five-cluster-maps-package": "analysis", "five-cluster-eman2-continue": "benchmark", "five-cluster-eman2-trajectory": "analysis", "five-cluster-eman2-iter": "analysis", "start-choice": "analysis", "five-cluster-iter-fsc": "analysis", "average-compare": "analysis", "ribosome-ctf-check": "analysis", "sfsc-fast-tests": "validation", "fast-validate": "validation", "score-landscape": "analysis", "ribosome-flip-prep": "data", "relion-fetch": "benchmark", "average-fixes": "analysis", "relion-score": "analysis", "tilt-rule": "analysis", "ribosome-ctf-k-check": "analysis", "nested-pose-check": "analysis", "share-collaborator": "data", "relfinal-check": "analysis", "apoferritin-prep": "data", "halves-trajectory": "analysis", "apoferritin-report": "analysis", "pose-convention-11843": "analysis", "sym-tests": "validation", "sym-frame-check": "analysis", "sym-noise-test": "validation", "sym-score": "analysis", "sym-axes": "analysis", "sym-noise-tests": "validation", "sym-sim": "benchmark", "prior-tests": "validation", "shiftctl-tests": "validation", "empiar11843-prep": "data", "pose-error-doc": "analysis", "pose-agreement-doc": "analysis", "start-misalignment": "analysis", "start-misalignment-dist": "analysis", "start-misalignment-axes": "analysis", "start-angle-outcome": "analysis", "input-start-final": "analysis", "pairwise-agreement": "analysis", "relion-iter-range": "analysis", "gpu-prior-tests": "validation", "dataset-pose-ambiguity": "analysis", "chlamy-hand-check": "analysis", "chlamy-relion-results": "analysis", "check-trajectory": "analysis", "stop-rule-records": "analysis", "keep-best": "analysis", "sim-truth-check": "analysis", "host-f32-check": "validation", "cone-axis-check": "analysis", "dk-global-selftests": "validation", "restart-rule-replay": "analysis", "bin2-timing": "benchmark", "relion-gpu-smoke": "validation", "ours-external-realdata": "validation", "ribosome-1400-tomograms": "data", "kr-plot": "analysis", "particle-map": "analysis", "model-fit": "analysis", "ref-fsc": "analysis", "soft-tests": "validation", "soft2-tests": "validation", "null-stop": "analysis", "schedule-eman2-continue": "benchmark", "schedule-fm": "benchmark", "schedule-review-changes": "benchmark",
    "ga-gradient-check": "validation", "analytical-gradient-check": "validation",
    "analytical-gradient-independent": "validation", "analytical-frame-precondition": "validation",
    "task3-true-poses": "validation",
    "check6-groel-masks": "data", "groel-frame-test": "data", "groel-missing-region": "data",
    "groel-original-match": "data",
}
NAME = re.compile(r"^Run_(?P<label>.+)_(?P<date>\d{4}-\d{2}-\d{2})_(?P<hour>\d{1,2}(am|pm))(?:_(?P<sfx>[b-z]))?$")
DATE_DIR = re.compile(r"^\d{4}-(" + "|".join(MONTHS) + r")-\d{2}$")
NUMERIC_DATE_DIR = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def date_folder(iso):
    """'2026-09-25' -> '2026-Sep-25' (fixed English codes, independent of the locale)."""
    y, m, d = iso.split("-")
    return f"{y}-{MONTHS[int(m) - 1]}-{d}"


def parse(name):
    m = NAME.match(name)
    if not m:
        raise ValueError(f"not a run name: {name!r} (expected Run_<label>_<YYYY-MM-DD>_<hour><am|pm>[_b])")
    return m.group("label"), m.group("date")


def kind_for(label):
    if label in KIND_OF_LABEL:
        return KIND_OF_LABEL[label]
    raise SystemExit(f"run label {label!r} has no kind: add it to runs.KIND_OF_LABEL (one of {KINDS})")


def _date_dirs(base):
    if not base.exists():
        return []
    return [p for p in base.iterdir() if p.is_dir() and (DATE_DIR.match(p.name) or NUMERIC_DATE_DIR.match(p.name))]


def _find(base, name):
    hits = [d / name for d in _date_dirs(base) if (d / name).exists()]                       # <date>/<run>
    hits += [d / k / name for d in _date_dirs(base) for k in KINDS if (d / k / name).exists()]   # <date>/<kind>/<run>
    legacy = base / LEGACY / name
    if legacy.exists():
        hits.append(legacy)
    if len(hits) > 1:
        raise SystemExit(f"run name {name!r} is not unique: {[str(h) for h in hits]}")
    return hits[0] if hits else None


class Home:
    """`Home / name` -> that run's folder (existing, else where a new one goes)."""

    def __init__(self, base):
        self.base = base

    def __truediv__(self, name):
        name = str(name)
        if "/" in name:                       # "Run_x/seeds/baseline": find the run, then descend
            head, rest = name.split("/", 1)
            return (self / head) / rest
        found = _find(self.base, name)
        if found is not None:
            return found
        label, date = parse(name)
        kind_for(label)                       # the label must still be registered (it says what the run is)
        return self.base / date_folder(date) / name

    def exists(self):
        return self.base.exists()

    def iterdir(self):
        """Every run folder, in any layout, sorted by name."""
        out = [p for d in _date_dirs(self.base) for p in d.glob("Run_*")]
        out += [p for d in _date_dirs(self.base) for k in KINDS for p in (d / k).glob("Run_*")]
        out += list((self.base / LEGACY).glob("Run_*"))
        return iter(sorted(out, key=lambda p: p.name))

    def __str__(self):
        return str(self.base)

    __fspath__ = __str__


RESULTS_HOME = Home(RESULTS)
LOGS_HOME = Home(LOGS)


def glob_runs(pattern):
    """Run folders (any layout) whose name matches a shell pattern, sorted by name."""
    import fnmatch
    return [p for p in RESULTS_HOME.iterdir() if fnmatch.fnmatch(p.name, pattern)]


def _summary(p):
    """(title, detail, summary file) from a run's markdown summary: its first heading without "(generated by ...)",
    and its first line of text."""
    mds = sorted(f for f in p.glob("*.md"))
    if not mds:
        return "", "", None
    title, detail = "", ""
    for line in mds[0].read_text(errors="replace").splitlines():
        t = line.strip()
        if not t:
            continue
        if not title and t.startswith("#"):
            title = re.sub(r"\s*\(generated by [^)]*\)", "", t.lstrip("#").strip())
        elif title and not t.startswith(("#", "|", "<!--")):
            detail = t
            break
    return title, detail, mds[0]


def results_index():
    """results/INDEX.md: every run by day, newest first: started, run, what it is, summary, figures, commit. Untracked
    (results/ is ignored), so writing it at the end of a run never makes the tree dirty."""
    out = RESULTS / "INDEX.md"
    days = {}
    for p in RESULTS_HOME.iterdir():
        try:
            label, date = parse(p.name)
        except ValueError:
            continue
        prov = p / "provenance.json"
        try:
            rec = json.load(open(prov)) if prov.exists() else {}
        except ValueError:
            rec = {}
        git = rec.get("git", {}) if isinstance(rec.get("git"), dict) else {}
        title, detail, md = _summary(p)
        figs = sorted(f.name for f in p.glob("fig-*.png"))
        rel = p.relative_to(RESULTS)
        hour = NAME.match(p.name).group("hour")
        days.setdefault(date, []).append(dict(name=p.name, rel=str(rel), label=label, hour=hour, title=title or label,
                                              detail=detail, md=md.name if md else None, figs=figs,
                                              commit=(git.get("commit") or "")[:7], clean=git.get("clean")))
    hour_key = lambda h: (int(h[:-2]) % 12) + (12 if h.endswith("pm") else 0)
    L = ["# Results: every run, by day, newest first\n",
         "Generated by `runs.py` (`python3 runs.py index`, and at the end of every run); do not edit. Each row: when the "
         "run started, the run (its folder), what it is (the title and first line of its summary), its summary file and "
         "its figures, and the commit it ran at (* = the tree was not clean). Runs since 18 Oct 2026 are in "
         "`<day>/<run>/`; earlier ones in `<day>/<kind>/<run>/`. The work log (`WORKLOG.md`) says why each run was made "
         "and what it showed; `claims/CLAIMS.md` lists the headline numbers with their runs.\n",
         f"{sum(len(v) for v in days.values())} runs on {len(days)} days.\n"]
    for date in sorted(days, reverse=True):
        L += [f"\n## {date_folder(date)}\n", "| started | run | what it is | summary | figures | commit |", "|---|---|---|---|---|---|"]
        for r in sorted(days[date], key=lambda r: (hour_key(r["hour"]), r["name"]), reverse=True):
            what = r["title"] + (f": {r['detail'][:160]}" if r["detail"] else "")
            what = what.replace("|", "/")
            figs = ", ".join(f"[{f[4:-4]}]({r['rel']}/{f})" for f in r["figs"][:6]) + (" ..." if len(r["figs"]) > 6 else "")
            L.append(f"| {r['hour']} | [`{r['name']}`]({r['rel']}/) | {what} | " + (f"[{r['md']}]({r['rel']}/{r['md']})" if r["md"] else "-")
                     + f" | {figs or '-'} | {r['commit']}{'' if r['clean'] in (True, None) else '*'} |")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "results-index":
        print(results_index())
    else:
        raise SystemExit(__doc__)
