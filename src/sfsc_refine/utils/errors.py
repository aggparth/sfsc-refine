"""Errors a user can cause and fix, and failed external programs.

- `UserError`: a problem with what a program was given (options, settings, input files or run folders); the message says
  what is wrong and, where it can, how to fix it. A console program's `main` is wrapped with `program`, which stops it with
  "<program>: <message>" and status 1 and no traceback, as an unknown option does (utils.cli.Options.check). Unlike an
  `assert`, the check also runs under `python -O`. It is an Exception, so the RELION External job's handler still writes
  RELION_JOB_EXIT_FAILURE, and utils.progress records the run as failed with the message.
- `CommandFailed`: an external program (RELION, pytom, ssh, ...) exited with an error; the message names the command and,
  where there is one, its log. The traceback is kept (it may be a bug of ours or of the machine).
- Checks of this package's own consistency (array shapes, the order of additions, invariants of the files it writes)
  stay `assert`: a failure there is a bug, not a user's mistake.
"""
import functools
import os
import sys


class UserError(Exception):
    """A problem with the options, settings or input files; the message is shown to the user as it is."""


class CommandFailed(RuntimeError):
    """An external program exited with an error."""


def program(main):
    """Wrap a console program's main: a UserError stops it with one line ("<program>: <message>", status 1)."""
    @functools.wraps(main)
    def run(*a, **k):
        try:
            return main(*a, **k)
        except UserError as e:
            name = os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else ""
            if not name or name.endswith(".py") or name == "-c":
                name = main.__module__
            raise SystemExit(f"{name}: {e}") from None
    run.sfsc_program = True
    return run
