"""Folder names: the day folder, the run folder and the arm folder, from three settings; each arm's config.json.

Settings (config.py; the defaults give the names this project has used since 18 Oct 2026):

    day_folder   {yyyy}-{Mon}-{dd}                       results/<day>/<run>/ and logs/<day>/<run>/   e.g. 2026-Dec-10
    run_folder   Run_{label}_{yyyy}-{mm}-{dd}_{hour}     a run folder, e.g. Run_real-align_2026-12-10_6pm (then _b, _c, ...
                                                         if that name is taken)
    arm_folder   {unit}/{half}/{method}                  one half of one method inside a run, e.g. c0/A/trans_fast,
                                                         ribosome_aligned/B/trans_x

Fields: yyyy, mm, dd (numbers), Mon (Jan .. Dec, fixed English codes, independent of the locale: a month in letters cannot
be read as a day), hour (3pm, 12am), label (what the run is: real-align, five-cluster-align, ...); unit (a simulated set's
cluster c<k>, or a real set's name), half (A or B), method (the arm's method folder name). The day and run patterns must
give a date (yyyy, dd, and mm or Mon), the run pattern also the label; the arm pattern must hold unit, half and method, so
two arms never share a folder. The run-name parser is built from the same pattern, so building and reading cannot disagree;
names made with the defaults are always read too (runs made before a pattern was changed).

config.json (every arm, written when the arm starts): the program, set, unit, half and method (the arm's identity), the
command-line options, the patterns in use and the commit. An invocation that resumes the arm appends its options and commit
to "resumes"; one whose identity differs stops (UserError): the folder holds another arm. `find_arm` finds an arm by its
identity: through config.json, or for arms written before config.json existed, through the default layout.

Provided: `pattern`, `day_folder`, `run_name`, `match_run`, `parse_run`, `is_run_name`, `is_day_folder`, `arm_dir`,
`write_arm_config`, `read_arm_config`, `arms`, `find_arm`, `arm_files`.
"""
import functools
import json
import os
import re
import string
import time
from pathlib import Path

from sfsc_refine import config
from sfsc_refine.utils.errors import UserError

DEFAULT = {"day_folder": "{yyyy}-{Mon}-{dd}",                 # the names used since 18 Oct 2026 (config.TEXT holds the same)
           "run_folder": "Run_{label}_{yyyy}-{mm}-{dd}_{hour}",
           "arm_folder": "{unit}/{half}/{method}"}
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
DATE_FIELDS = {"yyyy": r"\d{4}", "mm": r"\d{2}", "dd": r"\d{2}", "Mon": "(?:" + "|".join(MONTHS) + ")"}
RUN_FIELDS = dict(DATE_FIELDS, hour=r"\d{1,2}(?:am|pm)", label=r".+?")   # shortest label: a final _b is the suffix
ARM_FIELDS = ("unit", "half", "method")
CONFIG = "config.json"
IDENTITY = ("program", "set", "unit", "half", "method")
SUFFIX = r"(?:_(?P<sfx>[b-z]))?"                                 # a second run started in the same hour: _b, _c, ...
NUMERIC_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")                # day folders of runs before 18 Oct 2026


def _fields(p):
    """The field names of a pattern, in order; refuses format specs, conversions and positional fields."""
    out = []
    for _, name, spec, conv in string.Formatter().parse(p):
        if name is None:
            continue
        if not name or spec or conv:
            raise UserError(f"folder pattern {p!r}: fields are plain {{name}} (no format, conversion or empty {{}})")
        out.append(name)
    return out


def check(kind, p):
    """Raise UserError if pattern p is not a valid `kind` pattern (day_folder, run_folder, arm_folder)."""
    names = _fields(p)
    allowed = {"day_folder": DATE_FIELDS, "run_folder": RUN_FIELDS, "arm_folder": dict.fromkeys(ARM_FIELDS)}[kind]
    unknown = sorted(set(names) - set(allowed))
    if unknown:
        raise UserError(f"setting {kind} = {p!r}: unknown field(s) {unknown}; known: {sorted(allowed)}")
    if kind == "arm_folder":
        missing = [f for f in ARM_FIELDS if f not in names]
        parts = p.split("/")
        if missing:
            raise UserError(f"setting arm_folder = {p!r}: needs {{unit}}, {{half}} and {{method}} (missing {missing}), "
                            "so two arms never share a folder")
        if p.startswith("/") or any(x in ("", ".", "..") for x in parts):
            raise UserError(f"setting arm_folder = {p!r}: a relative path inside the run folder (no leading /, // , . or ..)")
        return
    if "/" in p or not p.strip():
        raise UserError(f"setting {kind} = {p!r}: one folder name (no /)")
    if not ("yyyy" in names and "dd" in names and ("mm" in names or "Mon" in names)):
        raise UserError(f"setting {kind} = {p!r}: needs a date: {{yyyy}}, {{dd}} and {{mm}} or {{Mon}}")
    if kind == "run_folder" and "label" not in names:
        raise UserError(f"setting run_folder = {p!r}: needs {{label}} (what the run is)")


def pattern(kind):
    """The pattern in use for `kind` (setting, else the default), checked."""
    p = config.get(kind) or DEFAULT[kind]
    check(kind, p)
    return p


def _date_fields(when):
    """{yyyy, mm, dd, Mon, hour} of a time.struct_time, or of an ISO date 'YYYY-MM-DD' (hour then empty)."""
    if isinstance(when, str):
        y, m, d = when.split("-")
        return dict(yyyy=y, mm=m, dd=d, Mon=MONTHS[int(m) - 1], hour="")
    return dict(yyyy=time.strftime("%Y", when), mm=time.strftime("%m", when), dd=time.strftime("%d", when),
                Mon=MONTHS[when.tm_mon - 1],
                hour=time.strftime("%I%p", when).lstrip("0").lower())   # %I is zero-padded: 3pm, not 03pm


def day_folder(when):
    """The day folder of a date ('YYYY-MM-DD') or a time.struct_time, e.g. '2026-Dec-10'."""
    return pattern("day_folder").format(**_date_fields(when))


def run_name(label, when=None):
    """A new run's folder name (without the _b, _c suffix a taken name gets), e.g. 'Run_real-align_2026-12-10_6pm'."""
    if not label or "/" in label:
        raise UserError(f"run label {label!r}: a non-empty name without /")
    return pattern("run_folder").format(label=label, **_date_fields(when or time.localtime()))


@functools.lru_cache(maxsize=None)
def _compiled(p, kind, tail):
    return re.compile(_regex(p, RUN_FIELDS if kind == "run" else DATE_FIELDS) + tail)


def _regex(p, fields):
    out, seen = ["^"], set()
    for literal, name, _, _ in string.Formatter().parse(p):
        out.append(re.escape(literal))
        if name is None:
            continue
        out.append(f"(?P={name})" if name in seen else f"(?P<{name}>{fields[name]})")
        seen.add(name)
    return "".join(out)


def _run_regexes():
    ps = [pattern("run_folder")] + ([DEFAULT["run_folder"]] if pattern("run_folder") != DEFAULT["run_folder"] else [])
    return [_compiled(p, "run", SUFFIX + "$") for p in ps]


def match_run(name):
    """{label, date (YYYY-MM-DD), hour ('' if the pattern has none), sfx} of a run folder name, or None."""
    for rx in _run_regexes():
        m = rx.match(name)
        if m:
            g = m.groupdict()
            mm = g.get("mm") or f"{MONTHS.index(g['Mon']) + 1:02d}"
            return dict(label=g["label"], date=f"{g['yyyy']}-{mm}-{g['dd']}", hour=g.get("hour") or "", sfx=g.get("sfx"))
    return None


def parse_run(name):
    """(label, 'YYYY-MM-DD') of a run folder name; ValueError if it is not one."""
    m = match_run(name)
    if m is None:
        raise ValueError(f"not a run name: {name!r} (setting run_folder = {pattern('run_folder')!r}, then _b, _c, ... "
                         "if the name was taken)")
    return m["label"], m["date"]


def is_run_name(name):
    return match_run(name) is not None


def is_day_folder(name):
    """True for a day folder of the pattern in use, of the default pattern, or of the numeric YYYY-MM-DD layout."""
    ps = {pattern("day_folder"), DEFAULT["day_folder"]}
    return bool(NUMERIC_DAY.match(name)) or any(_compiled(p, "day", "$").match(name) for p in ps)


def _check_value(field, v):
    v = str(v)
    if not v or "/" in v or v in (".", ".."):
        raise UserError(f"arm {field} {v!r}: a non-empty name without /")
    return v


def arm_dir(run_dir, unit, half, method, default=False):
    """The folder of one arm (one half of one method) inside a run folder, by the arm_folder pattern (or the default
    layout <unit>/<half>/<method> with default=True)."""
    p = DEFAULT["arm_folder"] if default else pattern("arm_folder")
    return Path(run_dir) / p.format(unit=_check_value("unit", unit), half=_check_value("half", half),
                                    method=_check_value("method", method))


def _git_commit():
    from sfsc_refine.utils import provenance
    st = provenance.git_state()
    c = st.get("commit") or ""
    return None if not re.fullmatch(r"[0-9a-f]{40}", c) else c + ("" if st.get("clean") else " (uncommitted changes)")


def _dump(path, obj):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_arm_config(d, program, set, unit, half, method, options=None, extra=None):
    """Write (or, on a resume, extend) <d>/config.json; UserError if the folder holds an arm of another identity.
    `options`: the invocation's command-line options ({name: value}, switches True; default: this process's command line,
    utils.cli.options_given); `extra`: other settings to record."""
    if options is None:
        from sfsc_refine.utils.cli import options_given
        options = options_given()
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    ident = dict(program=program, set=set, unit=str(unit), half=half, method=method)
    entry = dict(written=time.strftime("%Y-%m-%d %H:%M:%S"), commit=_git_commit(), options=dict(options),
                 **(extra or {}))
    f = d / CONFIG
    if f.exists():
        rec = json.loads(f.read_text())
        diff = {k: (rec.get(k), ident[k]) for k in IDENTITY if rec.get(k) != ident[k]}
        if diff:
            raise UserError(f"{d} holds another arm: " + ", ".join(f"{k} {a!r} there, {b!r} here" for k, (a, b) in diff.items())
                            + "; use another run folder or method name")
        rec.setdefault("resumes", []).append(entry)
    else:
        rec = dict(ident, **entry, patterns={k: pattern(k) for k in DEFAULT}, resumes=[])
    _dump(f, rec)
    return rec


def read_arm_config(d):
    """The arm's config.json as a dict, or None if it has none (an arm written before config.json existed)."""
    f = Path(d) / CONFIG
    return json.loads(f.read_text()) if f.exists() else None


def arms(run_dir, **match):
    """[(arm folder, config)] of every arm with a config.json in the run folder whose config has the given values
    (e.g. unit="c0", half="A"), sorted by folder. Searches as deep as the arm patterns go; does not look inside an arm."""
    run_dir = Path(run_dir)
    depth = max(len(pattern("arm_folder").split("/")), len(DEFAULT["arm_folder"].split("/")))
    out = []
    for root, dirs, files in os.walk(run_dir):
        level = len(Path(root).relative_to(run_dir).parts)
        if CONFIG in files and level > 0:
            try:
                cfg = json.loads((Path(root) / CONFIG).read_text())
            except (OSError, ValueError):
                cfg = None
            if isinstance(cfg, dict) and all(k in cfg for k in ("unit", "half", "method")):
                if all(cfg.get(k) == (str(v) if k == "unit" else v) for k, v in match.items()):
                    out.append((Path(root), cfg))
                dirs[:] = []
                continue
        if level >= depth:
            dirs[:] = []
    return sorted(out, key=lambda x: str(x[0]))


def find_arm(run_dir, unit, half, method, must_exist=True):
    """The folder of an arm of an existing run, found by its identity: the pattern's folder (if its config.json, when it has
    one, agrees), the default layout's folder (arms written before config.json existed, or with the default pattern), else
    any arm folder whose config.json has this unit, half and method. UserError if none (must_exist) or several match."""
    unit = str(unit)
    for d in dict.fromkeys((arm_dir(run_dir, unit, half, method), arm_dir(run_dir, unit, half, method, default=True))):
        if d.is_dir():
            cfg = read_arm_config(d)
            if cfg is None or (cfg.get("unit"), cfg.get("half"), cfg.get("method")) == (unit, half, method):
                return d
    hits = arms(run_dir, unit=unit, half=half, method=method)
    if len(hits) > 1:
        raise UserError(f"{run_dir}: several arms {unit}/{half}/{method}: {[str(h) for h, _ in hits]}")
    if hits:
        return hits[0][0]
    if must_exist:
        raise UserError(f"{run_dir}: no arm unit {unit}, half {half}, method {method} (no config.json says so, and no folder "
                        f"{arm_dir(run_dir, unit, half, method).relative_to(run_dir)})")
    return arm_dir(run_dir, unit, half, method)


def arm_files(run_dir, name, legacy_glob=None):
    """Paths of the file `name` in every arm of a run: arms with a config.json, plus (arms written before config.json
    existed) the files matching legacy_glob, e.g. 'c*/*/*/record.json'. Sorted, without duplicates."""
    run_dir = Path(run_dir)
    found = {d / name for d, _ in arms(run_dir) if (d / name).exists()}
    if legacy_glob:
        found |= set(run_dir.glob(legacy_glob))
    return sorted(found)
