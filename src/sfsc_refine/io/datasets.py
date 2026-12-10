#!/usr/bin/env python3
"""Data-set specifications: one place that knows how the data sets differ.

Everything downstream (the pipelines, the ground-truth validation, the comparison tables) asks a DatasetSpec rather than
hardcoding a layout. `SPECS` maps a data-set name to its spec; `get(name)` looks one up. The sets differ in several ways that
matter:

                    40-degree        10-degree        GroEL
  layout            5 clusters x 2   7 clusters x 5   flat, no groups
                    x 100            x 100
  box               91^3             91^3             32^3
  mask              one shared       one shared       PER-PARTICLE
  ground-truth pose yes              yes              NONE

`SPECS` also holds the cone simulations (5 clusters x 5 groups of 100, box 91^3, one shared wedge mask, with or without
per-particle shifts) and the simulated sets with shifts only or rotations plus shifts.

The sets are described in the package file datasets.json (its "about" entry gives the fields), not in code; the setting
datasets_file adds a user's own file of the same format. `SPECS` is built from its simulated sets, `REAL` holds its real sets
(pipelines.real_data.SETS, the start poses, what pipelines.real_baselines reads).

A per-particle mask cannot be given to the optimiser as a single shared mask path, so `load` returns the masks themselves;
with no ground-truth angles, the pose-recovery check available for the simulated sets is not available for GroEL.

Provided: `DatasetSpec` with `SimulatedSpec` and `GroELSpec` (loading and ground-truth angles), `SPECS`, `REAL`, `get`, `read_sets`,
`truth_map` (the true map as the particles see it), and the data folders
`DATA_ROOT`, `PROJECT_DATA` and `WEDGE_MASK`. Running the module prints a one-line description of every spec.
"""
import json
import os

import numpy as np
from sfsc_refine import config

DATA_ROOT = config.get("source_data")
# The data folder (setting "data"): the cone simulations, and wedge_mask.mrc, a byte-for-byte copy of
# DATA_ROOT/1000_Masks/00.mrc that every run uses as the shared wedge mask.
PROJECT_DATA = config.get("data")
WEDGE_MASK = os.path.join(PROJECT_DATA, "wedge_mask.mrc")


class DatasetSpec:
    def __init__(self, name, root, clusters, groups, box, mask_mode, mask_path=None, has_gt_poses=True, notes="",
                 gt_mirror_axis0=False):
        self.name = name
        self.root = root
        self.clusters = clusters
        self.groups = groups              # subdirectory indices, [] when flat
        self.box = box
        self.mask_mode = mask_mode        # "shared" or "per_particle"
        self.mask_path = mask_path
        self.has_gt_poses = has_gt_poses
        self.notes = notes
        self.gt_mirror_axis0 = gt_mirror_axis0   # particles are the mirror image of the true map on array axis 0

    @property
    def n_shells(self):
        """Number of radial Fourier shells: n = floor(box/2) + 1. The number of shells drawn per evaluation, B, must be
        strictly less than this: the shell draw is without replacement, so B > n raises ValueError, and B == n removes
        the only source of variation between retries of a rejected step."""
        return self.box // 2 + 1

    # ---- loading -------------------------------------------------------
    def load(self, cluster, group, count):
        """Return (particles, masks_or_None, particle_ids).

        masks is None when the dataset uses one shared mask, in which case the
        caller passes mask_path through to the optimiser instead.
        particle_ids identify which records were loaded, so ground-truth poses
        can be matched back to them.
        """
        raise NotImplementedError

    def ground_truth_angles(self, cluster, group, particle_ids):
        """ZYZ Euler angles for the given particles, or None if unavailable."""
        return None

    def describe(self):
        g = f", groups {self.groups}" if self.groups else " (flat)"
        return (f"{self.name}: clusters {self.clusters}{g}, box {self.box}^3 "
                f"({self.n_shells} shells), {self.mask_mode} mask, "
                f"{'ground-truth poses available' if self.has_gt_poses else 'NO ground-truth poses'}")


class SimulatedSpec(DatasetSpec):
    """The 10- and 40-degree simulated sets: cluster/group subdirectories of
    numerically named .mrc files, one shared wedge mask, poses in data_config."""

    def load(self, cluster, group, count):
        from sfsc_refine.io.particles import z_score_normalize
        from sfsc_refine.io.mrc import READ_mrc
        d = os.path.join(self.root, "subtomograms", str(cluster), str(group))
        files = sorted((f for f in os.listdir(d) if f.endswith(".mrc")),
                       key=lambda x: int(x.split(".")[0]))
        if count is not None:
            files = files[:count]
        parts = [z_score_normalize(READ_mrc(os.path.join(d, f))) for f in files]
        ids = [int(f.split(".")[0]) for f in files]
        print(f"Loaded {len(parts)} particles from {d}")
        return parts, None, ids

    def ground_truth_angles(self, cluster, group, particle_ids):
        dj = json.load(open(os.path.join(self.root, "data_config.json")))
        by_id = {}
        for r in dj:
            if r["cluster_label"] != cluster:
                continue
            # The stored path may point at a folder that does not exist here, so
            # match on the trailing cluster/group/file components only.
            c, g, f = r["subtomogram"].split("/subtomograms/")[-1].split("/")
            if int(g) == group:
                by_id[int(f.split(".")[0])] = r["model"]["angle"]
        missing = [i for i in particle_ids if i not in by_id]
        if missing:
            raise KeyError(f"{len(missing)} particles have no ground-truth record, "
                           f"e.g. id {missing[0]}")
        return np.array([by_id[i] for i in particle_ids])


class GroELSpec(DatasetSpec):
    """GroEL: a flat set of particles each with its OWN mask, and no poses.

    cluster_labels.json maps GroEL_ES -> 0 (572 particles) and GroEL -> 1 (214).
    contamination.json records that the GroEL_ES set is contaminated with GroEL,
    so these two labels are not independent structures.
    """

    def load(self, cluster, group, count):
        from sfsc_refine.io.particles import z_score_normalize
        from sfsc_refine.io.mrc import READ_mrc
        dj = json.load(open(os.path.join(self.root, "data_config.json")))
        recs = [r for r in dj if cluster is None or r["cluster_label"] == cluster]
        recs = sorted(recs, key=lambda r: r["subtomogram"])
        if count is not None:
            recs = recs[:count]
        parts = [z_score_normalize(READ_mrc(r["subtomogram"])) for r in recs]
        masks = [READ_mrc(r["mask"]) for r in recs]
        ids = [os.path.basename(r["subtomogram"]) for r in recs]
        print(f"Loaded {len(parts)} GroEL particles with {len(masks)} per-particle masks")
        return parts, masks, ids

    def ground_truth_angles(self, cluster, group, particle_ids):
        return None     # data_config.json carries no model.angle for GroEL


FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "datasets.json")
KINDS = {"simulated": SimulatedSpec, "groel": GroELSpec}
FIELDS = dict(simulated=dict(required={"kind", "root", "clusters", "groups", "box", "mask", "truth_poses", "mirror_axis0"},
                             optional={"mask_file", "notes", "mask_note", "note"}),
              real=dict(required={"folder", "start_poses", "save_relative_poses", "baseline_particles"},
                        optional={"baseline_flip_signs", "note"}))
BASELINE_PARTICLES = ("as stored", "ribosome full size", "groel source", None)   # pipelines.real_baselines.frame


def resolve(ref):
    """'data:<rel>' -> under the data setting, 'source_data:<rel>' -> under the source_data setting, else the path as given."""
    for pre, base in (("source_data:", DATA_ROOT), ("data:", PROJECT_DATA)):
        if ref.startswith(pre):
            return os.path.join(base, ref[len(pre):])
    return ref


def _check(src, kind, name, e):
    f = FIELDS[kind]
    missing, unknown = f["required"] - set(e), set(e) - f["required"] - f["optional"]
    if missing or unknown:
        raise SystemExit(f"{src}: {kind} data set {name!r}: " + (f"missing {sorted(missing)} " if missing else "")
                         + (f"unknown {sorted(unknown)}" if unknown else ""))
    if kind == "simulated" and e["kind"] not in KINDS:
        raise SystemExit(f"{src}: data set {name!r}: kind {e['kind']!r}, one of {sorted(KINDS)}")
    if kind == "real" and e["baseline_particles"] not in BASELINE_PARTICLES:
        raise SystemExit(f"{src}: data set {name!r}: baseline_particles {e['baseline_particles']!r}, one of {BASELINE_PARTICLES}")


def read_sets(extra=None):
    """{"simulated": {...}, "real": {...}}: the package's datasets.json and, when the setting datasets_file names one, that
    file's sets (a name the package already has stops the run)."""
    sets = json.load(open(FILE))
    sources = [(FILE, sets)]
    extra = config.get("datasets_file") if extra is None else extra
    if extra:
        more = json.load(open(extra))
        have = set(sets["simulated"]) | set(sets["real"])
        for kind in ("simulated", "real"):
            dup = set(more.get(kind, {})) & have
            if dup:
                raise SystemExit(f"{extra}: data set name(s) the package already has: {sorted(dup)}")
            sets[kind] = dict(sets[kind], **more.get(kind, {}))
        sources.append((extra, more))
    for src, d in sources:
        for kind in ("simulated", "real"):
            for name, e in d.get(kind, {}).items():
                _check(src, kind, name, e)
    return sets


def spec_of(name, e):
    return KINDS[e["kind"]](name=name, root=resolve(e["root"]), clusters=e["clusters"], groups=e["groups"], box=e["box"],
                            mask_mode=e["mask"], mask_path=resolve(e["mask_file"]) if e.get("mask_file") else None,
                            has_gt_poses=e["truth_poses"], notes=e.get("notes", ""), gt_mirror_axis0=e["mirror_axis0"])


_SETS = read_sets()
SPECS = {name: spec_of(name, e) for name, e in _SETS["simulated"].items()}
# the real data sets: name -> dict(folder under the data setting, start_poses, save_relative_poses, baseline_particles, ...)
REAL = _SETS["real"]


def truth_map(name, cluster):
    """The true map of `cluster` as the particles of data set `name` see it: flipped on array axis 0 where the particles are its
    mirror image (gt_mirror_axis0), then rolled by +1 voxel on axis 0, i.e. the mirror about index 45.5, not 45. After the plain
    flip the particles sat one voxel off the true map on axis 0; with the roll the rigid alignment of the true-pose averages
    finds no shift.
    The mirror was measured as the wedge-weighted correlation of 12 particles with the true map (median peak z, as stored ->
    flipped): cone10 15.4 -> 31.2 and 21.4 -> 34.9; 0deg_loc10 15.4 -> 32.8 and 22.4 -> 36.2; the 10deg and 40deg sets are not
    mirrored: 10deg 22.3 -> 20.7 and 24.9 -> 12.1, 40deg 12.2 -> 11.5 and 12.0 -> 10.7.
    The particles are never flipped (the optimiser sees them as they are); only comparisons with the truth use this.
    READ_mrc returns the array that mrcfile returns (axis 0 is the first axis of the array)."""
    from sfsc_refine.io.mrc import READ_mrc
    spec = get(name)
    gt = READ_mrc(os.path.join(spec.root, "ground_truth", f"{cluster}.mrc")).astype(np.float64)
    return np.roll(np.flip(gt, 0), 1, axis=0) if spec.gt_mirror_axis0 else gt


def get(name):
    if name not in SPECS:
        raise SystemExit(f"unknown dataset {name!r}; choose from {sorted(SPECS)}")
    return SPECS[name]


if __name__ == "__main__":
    for k, s in SPECS.items():
        print(f"  {s.describe()}")
        if s.notes:
            print(f"      {s.notes}")
