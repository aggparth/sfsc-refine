"""Command-line handling shared by every console program.

- `exit_if_help(doc)`: with -h or --help a program prints its module's description and stops before reading settings, data or
  files, so asking for help never starts work.
- `Options`: the options a program accepts, declared once (OPTIONS in its module): `--name=value` options (`values`), bare
  `--name` switches (`flags`), options that were removed (`removed`, name -> why) and how many plain arguments it takes.
  `check(argv)` stops the program, before it does anything, on an option it does not know (with the nearest known name: a
  misspelt option was silently ignored before 10 Dec), on a removed one (with the reason), on a value option given without
  "=value" and on a switch given a value; `parse(argv)` checks and returns {name: value} of the value options, as the programs'
  own parsing did. `renamed` (old name -> (new name, values)) keeps old spellings working: `parse` reads --old=v as
  --new=values(v) (values: None, a dict of old -> new values, or a function) and prints a one-line note; an option given in
  both spellings stops the program. tests/cpu/test_cli.py checks that every option a program reads is declared, and that the example commands
  in the documentation pass.
"""
import difflib
import sys


def exit_if_help(doc, argv=None):
    """Print `doc` and exit with status 0 if -h or --help is among the arguments; otherwise return."""
    args = sys.argv[1:] if argv is None else argv
    if any(a in ("-h", "--help") for a in args):
        print((doc or "").strip() or "(no description)")
        raise SystemExit(0)


def options_given(argv=None):
    """{name: value} of the --name=value options and {name: True} of the --name switches given (an arm's config.json)."""
    out = {}
    for a in (sys.argv[1:] if argv is None else argv):
        if a.startswith("--"):
            k, eq, v = a[2:].partition("=")
            out[k] = v if eq else True
    return out


class Options:
    def __init__(self, values=(), flags=(), removed=None, positional=0, prog=None, renamed=None):
        self.values, self.flags = frozenset(values), frozenset(flags)
        self.removed = dict(removed or {})
        self.renamed = dict(renamed or {})
        self.positional, self.prog = positional, prog
        both = self.values & self.flags
        assert not both, f"declared as value and as switch: {sorted(both)}"
        bad = [o for o, (n, _) in self.renamed.items() if n not in self.values or (o != n and o in self.values | self.flags)]
        assert not bad, f"renamed options must map an undeclared name onto a declared value option: {bad}"

    def normalise(self, argv):
        """(argv with the old spellings in `renamed` replaced by the new ones, [notes])."""
        out, notes, seen = [], [], {}
        for a in argv:
            name, eq, v = a[2:].partition("=") if a.startswith("--") else ("", "", "")
            if name in self.renamed and eq:
                new, values = self.renamed[name]
                nv = values(v) if callable(values) else (values or {}).get(v, v)
                if (new, nv) != (name, v):
                    notes.append(f"--{name}={v} is now --{new}={nv} (the old spelling still works)")
                a, name = f"--{new}={nv}", new
            if name:
                if name in seen and seen[name] != a and name in self.values:
                    raise SystemExit(f"{self.prog or 'this program'}: --{name} given twice ({seen[name]} and {a}; "
                                     "an old and a new spelling?)")
                seen[name] = a
            out.append(a)
        return out, notes

    def known(self):
        return sorted(self.values | self.flags)

    def problems(self, argv):
        """[(argument, message)] for every argument this program does not accept (old spellings in `renamed` are accepted)."""
        out, plain = [], 0
        for a in self.normalise(argv)[0]:
            if a in ("-h", "--help"):
                continue
            if not a.startswith("--"):
                plain += 1
                if plain > self.positional:
                    out.append((a, f"unexpected argument {a!r} (options are --name=value or --name)"))
                continue
            name, eq, _ = a[2:].partition("=")
            if name in self.removed:
                out.append((a, f"--{name} was removed: {self.removed[name]}"))
            elif name in self.values and not eq:
                out.append((a, f"--{name} needs a value: --{name}=VALUE"))
            elif name in self.flags and eq:
                out.append((a, f"--{name} is a switch: give --{name} without a value"))
            elif name not in self.values and name not in self.flags:
                near = difflib.get_close_matches(name, self.known(), n=1, cutoff=0.75)
                out.append((a, f"unknown option --{name}" + (f" (did you mean --{near[0]}?)" if near else "")))
        return out

    def check(self, argv=None):
        argv = sys.argv[1:] if argv is None else argv
        bad = self.problems(argv)
        if bad:
            raise SystemExit(f"{self.prog or 'this program'}: " + "; ".join(m for _, m in bad)
                             + "\nknown options: " + " ".join("--" + k + ("=..." if k in self.values else "") for k in self.known())
                             + "\n(-h for the description)")

    def parse(self, argv=None):
        argv = sys.argv[1:] if argv is None else argv
        argv, notes = self.normalise(argv)
        self.check(argv)
        for n in notes:
            print(f"{self.prog or 'this program'}: note: {n}", file=sys.stderr, flush=True)
        return dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
