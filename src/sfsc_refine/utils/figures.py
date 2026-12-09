#!/usr/bin/env python3
"""Figure helpers for each run: drawn only from what the run saved; nothing is re-run.

Each figure is written into the run's own folder as fig-<name>.png and .pdf, with the plotted numbers as fig-<name>.json
beside it (`save`). Figure functions are registered per run label in the dict `FIGURES` (label -> function taking the run
folder and returning the figure names made); a run script calls `draw(out)` at its end, which looks up the function of the run's
label, runs it and rewrites results/INDEX.md (a failure there never fails the run). `plt_style` sets the common matplotlib
style.

Colours follow the entity across all figures (categorical slots in fixed order, light surface): new optimiser blue, analytical
orange, R_Adam aqua, analytical (fixed) yellow; datasets 10-degree blue, 40-degree orange. Two of the colours sit below 3:1
contrast on the surface, so every figure has a legend or direct labels and its data file.

Was: run_figures.py.
"""
import json
import os

os.environ.setdefault("MPLBACKEND", "Agg")

from sfsc_refine.utils import paths as runs

SLOT = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948")
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e2e1dc", "#fcfcfb"
FIGURES = {}


def plt_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "lines.linewidth": 2, "axes.titlesize": 9, "axes.titlecolor": INK})
    return plt


def save(fig, out, name, data):
    fig.tight_layout()
    fig.savefig(out / f"fig-{name}.png", dpi=150)
    fig.savefig(out / f"fig-{name}.pdf")
    (out / f"fig-{name}.json").write_text(json.dumps(data, indent=1, default=float))
    import matplotlib.pyplot as plt
    plt.close(fig)
    return f"fig-{name}"


# ---------------------------------------------------------------------------------------------- driver
def draw(out):
    out = runs.RESULTS_HOME / out if isinstance(out, str) else out
    label, _ = runs.parse(out.name)
    f = FIGURES.get(label)
    if f is None:
        print(f"{out.name}: no figure function for label {label!r}")
        return []
    made = f(out)
    print(f"{out.name}: {', '.join(made) if made else 'nothing to plot (no results saved)'}")
    try:                                     # results/INDEX.md lists every run; never fail a run over it
        runs.results_index()
    except Exception as e:                   # noqa: BLE001
        print(f"results/INDEX.md not updated: {e}")
    return made
