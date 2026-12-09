"""Command-line help shared by every console program: with -h or --help a program prints its module's description and stops
before reading settings, data or files, so asking for help never starts work."""
import sys


def exit_if_help(doc, argv=None):
    """Print `doc` and exit with status 0 if -h or --help is among the arguments; otherwise return."""
    args = sys.argv[1:] if argv is None else argv
    if any(a in ("-h", "--help") for a in args):
        print((doc or "").strip() or "(no description)")
        raise SystemExit(0)
