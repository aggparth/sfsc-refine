"""Run settings, carried by the objective (phase 3 step 1, 11 Dec 2026).

Until 11 Dec 2026 these were module-wide variables that callers set from outside: `objective.gpu.SHELLS` and `GBATCH`,
`objective.stream.SHELLS`, `GBATCH`, `SBATCH`, `WVOL`, `WSCALE`, `WEPS` and `CACHE_GB`, `optimise.passes.HOST_FLOAT32` and
`geometry.wedge_masks.HALF_ANGLE_DEG`. A rise of K inside a pass was once written into the wrong module that way (the fault fixed
on 10 Dec 2026: streamed runs kept the pass's starting shells). Now a run builds one `RunSettings`, `optimise.passes` hands it to
the objective of each pass (with that pass's shells), the objective keeps it, and a rise of K calls `Objective.set_shells` on the
running objective (`k_selection.kratchet.KRatchet.apply`). Assigning or reading one of the old module names raises an error that
names the setting to use instead (`guard`).

  shells          (lo, hi): the objective's shells lo..hi-1; K gives (1, K + 1) (`with_shells`)
  gbatch          particles per batch of the gradient (memory only: each particle's gradient is computed on its own)
  sbatch          objective.stream: particles per stream batch in evaluate, a multiple of the sums' batch (5)
  cache_gb        objective.stream: GiB of particle coefficients kept on the GPU after their first use; None: the setting
                  stream_cache_gb (sfsc_refine.config)
  weight_volumes  objective.stream: None, or the per-particle weight volumes W_i (n arrays (s, s, s), full centred grid, index
                  s // 2 = zero frequency), the particles premultiplied by the contrast transfer function (RELION 5
                  pseudo-subtomograms)
  wscale          objective.stream with weight volumes: c in W~_i(xi) = W_i(c R_i xi); s / (s + 1) for RELION's even box s on
                  the odd box s + 1 used here, 1.0 when W is given on this grid
  weps            objective.stream with weight volumes: a voxel counts for particle i when W~_i > weps x max(W_i)
  host_float32    optimise.passes: the particles stay float32 on the host and are re-centred by exact whole-voxel rolls (code
                  "stream" only; the RELION 5 External job)
  half_angle      the wedge's half angle in degrees (geometry.wedge_masks; 60 for the ribosome data, else the data set's
                  manifest)

The defaults are the values the module variables had, so a run that sets nothing behaves as before.
"""
import types
from dataclasses import dataclass, replace

# the old module-wide names: module -> {old name: RunSettings field}
MOVED = {
    "sfsc_refine.objective.gpu": dict(SHELLS="shells", GBATCH="gbatch"),
    "sfsc_refine.objective.stream": dict(SHELLS="shells", GBATCH="gbatch", SBATCH="sbatch", CACHE_GB="cache_gb",
                                         WVOL="weight_volumes", WSCALE="wscale", WEPS="weps"),
    "sfsc_refine.optimise.passes": dict(HOST_FLOAT32="host_float32"),
    "sfsc_refine.geometry.wedge_masks": dict(HALF_ANGLE_DEG="half_angle"),
}


@dataclass(frozen=True, eq=False)
class RunSettings:
    shells: tuple = (1, 46)
    gbatch: int = 8
    sbatch: int = 40
    cache_gb: float = None
    weight_volumes: object = None
    wscale: float = 1.0
    weps: float = 1e-3
    host_float32: bool = False
    half_angle: float = 60.0

    def __post_init__(self):
        lo, hi = self.shells
        if not (int(lo) == lo and int(hi) == hi and 0 <= lo < hi):
            raise ValueError(f"RunSettings.shells {self.shells}: (lo, hi) with 0 <= lo < hi")
        object.__setattr__(self, "shells", (int(lo), int(hi)))
        if int(self.gbatch) < 1 or int(self.sbatch) < 1:
            raise ValueError(f"RunSettings: gbatch {self.gbatch} and sbatch {self.sbatch} must be at least 1")

    def with_shells(self, K):
        """The same settings on shells 1..K."""
        return replace(self, shells=(1, int(K) + 1))


class _Guarded(types.ModuleType):
    """A module whose moved names (MOVED) raise on assignment and on reading."""

    def __setattr__(self, k, v):
        moved = MOVED.get(self.__name__, {})
        if k in moved:
            raise AttributeError(_moved_message(self.__name__, k, moved[k]))
        super().__setattr__(k, v)

    def __getattr__(self, k):                          # called only for names the module does not have
        moved = MOVED.get(self.__name__, {})
        if k in moved:
            raise AttributeError(_moved_message(self.__name__, k, moved[k]))
        raise AttributeError(f"module {self.__name__!r} has no attribute {k!r}")


def _moved_message(mod, name, field):
    return (f"{mod}.{name} is no longer a module setting (11 Dec 2026): pass RunSettings({field}=...) "
            f"(sfsc_refine.objective.settings) to the run, or call Objective.set_shells(K) for the shells of a running objective")


def guard(module):
    """Make the old names of `module` (one of MOVED) raise on assignment and on reading (nothing for a module run as a script)."""
    if module.__name__ in MOVED:
        module.__class__ = _Guarded
