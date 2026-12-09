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

A per-particle mask cannot be given to the optimiser as a single shared mask path, so `load` returns the masks themselves;
with no ground-truth angles, the pose-recovery check available for the simulated sets is not available for GroEL.

Provided: `DatasetSpec` with `SimulatedSpec` and `GroELSpec` (loading and ground-truth angles), `SPECS`, `get`,
`truth_map` (the true map as the particles see it), and the data folders
`DATA_ROOT`, `PROJECT_DATA` and `WEDGE_MASK`. Running the module prints a one-line description of every spec.

Was: dataset_specs.py.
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
    def __init__(self, name, root, clusters, groups, box, mask_mode,
                 mask_path=None, has_gt_poses=True, default_gpu_batch=5,
                 default_particles=100, default_B=25, default_angle_step=1.98,
                 notes="", gt_mirror_axis0=False):
        self.name = name
        self.root = root
        self.clusters = clusters
        self.groups = groups              # subdirectory indices, [] when flat
        self.box = box
        self.mask_mode = mask_mode        # "shared" or "per_particle"
        self.mask_path = mask_path
        self.has_gt_poses = has_gt_poses
        self.default_gpu_batch = default_gpu_batch
        self.default_particles = default_particles
        self.default_B = default_B
        self.default_angle_step = default_angle_step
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


SPECS = {
    "40deg": SimulatedSpec(
        name="40deg",
        root=f"{DATA_ROOT}/subtomograms_40_degrees_Uniform/30/0.1",
        clusters=[0, 1, 2, 3, 4], groups=[0, 1], box=91,
        mask_mode="shared",
        # Not the set's own wedge-mask.mrc, which reads back with axes 0 and 2 swapped under io.mrc.READ_mrc.
        mask_path=WEDGE_MASK,          # = DATA_ROOT/1000_Masks/00.mrc byte for byte
        default_gpu_batch=5, default_particles=100,
        default_B=25, default_angle_step=1.98,
        notes="group 0 = particles 0-99, group 1 = 100-199"),

    "10deg": SimulatedSpec(
        name="10deg",
        root=f"{DATA_ROOT}/subtomograms_10_degrees_Uniform/30/0.1",
        clusters=[0, 1, 2, 3, 4, 5, 6], groups=[0, 1, 2, 3, 4], box=91,
        mask_mode="shared",
        # As for the 40-degree set, the set's own wedge-mask.mrc is not used: it scores 0.435 power-inside / 0.870
        # low-power-outside against 0.886 / 1.000 for 1000_Masks/00.mrc. Both read back with axes 0 and 2 swapped
        # under READ_mrc, and both have identical volume fractions (0.3495), so only the power-spectrum test
        # distinguishes them.
        mask_path=WEDGE_MASK,          # = DATA_ROOT/1000_Masks/00.mrc byte for byte
        default_gpu_batch=5, default_particles=100,
        default_B=25, default_angle_step=1.98,
        notes="7 clusters, 5 groups of 100; group g holds particles g*100..g*100+99"),

    "cone10": SimulatedSpec(
        name="cone10",
        root=f"{PROJECT_DATA}/subtomograms_10_degrees_cone_loc_0/30/0.1",
        clusters=[0, 1, 2, 3, 4], groups=[0, 1, 2, 3, 4], box=91,
        mask_mode="shared",
        # The set's own wedge-mask.mrc is the correct wedge with axes 0 and 2 swapped (as for the 10deg and 40deg sets);
        # the shared 00.mrc, kept as wedge_mask.mrc in the data folder, is used instead.
        mask_path=WEDGE_MASK, gt_mirror_axis0=True,
        default_gpu_batch=5, default_particles=100,
        default_B=25, default_angle_step=1.98,
        notes="cone simulation of 18 Oct 2026: angle_range 10, loc 0, SNR 0.1; 5 proteins (1FNT, 1BXR, 1QO1, 2GHO, 2IDB) "
              "x 5 groups of 100; spacing 4 (subtomogram_generation__op.json)"),

    # The cone sets with shifts: loc_proportion 10 (shifts up to +-4.5 voxels per axis), 5 proteins x 5 groups of 100.
    # Mask and mirror as cone10; in the 0-degree set the measured shift is (-loc0, loc1, loc2) + a constant, to 0.03-0.05 voxel.
    "cone10_loc10": SimulatedSpec(
        name="cone10_loc10",
        root=f"{PROJECT_DATA}/subtomograms_10_degrees_cone_loc_10/30/0.1",
        clusters=[0, 1, 2, 3, 4], groups=[0, 1, 2, 3, 4], box=91,
        mask_mode="shared", mask_path=WEDGE_MASK, gt_mirror_axis0=True,
        default_gpu_batch=5, default_particles=100, default_B=25, default_angle_step=1.98,
        notes="cone simulation of 24 Oct 2026: angle_range 10, loc 10, SNR 0.1; 5 proteins x 5 groups of 100"),

    "cone0_loc10": SimulatedSpec(
        name="cone0_loc10",
        root=f"{PROJECT_DATA}/subtomograms_0_degrees_cone_loc_10/30/0.1",
        clusters=[0, 1, 2, 3, 4], groups=[0, 1, 2, 3, 4], box=91,
        mask_mode="shared", mask_path=WEDGE_MASK, gt_mirror_axis0=True,
        default_gpu_batch=5, default_particles=100, default_B=25, default_angle_step=1.98,
        notes="cone simulation of 24 Oct 2026: angle_range 0 (no rotation), loc 10, SNR 0.1; 5 proteins x 5 groups of 100"),

    # The cone set with 20-degree rotations and shifts. Mask and mirror as the other loc 10 sets; the decoding of the stored
    # angles and of the stored loc after un-rotating was checked on the data.
    "cone20_loc10": SimulatedSpec(
        name="cone20_loc10",
        root=f"{PROJECT_DATA}/subtomograms_20_degrees_cone_loc_10/30/0.1",
        clusters=[0, 1, 2, 3, 4], groups=[0, 1, 2, 3, 4], box=91,
        mask_mode="shared", mask_path=WEDGE_MASK, gt_mirror_axis0=True,
        default_gpu_batch=5, default_particles=100, default_B=25, default_angle_step=1.98,
        notes="cone simulation of 24 Oct 2026: angle_range 20, loc 10, SNR 0.1; 5 proteins x 5 groups of 100"),

    # The remaining cone sets. Mask, mirror and the decoding of the stored angles (and for cone40_loc10 the stored loc after
    # un-rotating) were checked on the data.
    "cone20": SimulatedSpec(
        name="cone20",
        root=f"{PROJECT_DATA}/subtomograms_20_degrees_cone_loc_0/30/0.1",
        clusters=[0, 1, 2, 3, 4], groups=[0, 1, 2, 3, 4], box=91,
        mask_mode="shared", mask_path=WEDGE_MASK, gt_mirror_axis0=True,
        default_gpu_batch=5, default_particles=100, default_B=25, default_angle_step=1.98,
        notes="cone simulation of 20 Oct 2026: angle_range 20, loc 0, SNR 0.1; 5 proteins x 5 groups of 100"),

    "cone40": SimulatedSpec(
        name="cone40",
        root=f"{PROJECT_DATA}/subtomograms_40_degrees_cone_loc_0/30/0.1",
        clusters=[0, 1, 2, 3, 4], groups=[0, 1, 2, 3, 4], box=91,
        mask_mode="shared", mask_path=WEDGE_MASK, gt_mirror_axis0=True,
        default_gpu_batch=5, default_particles=100, default_B=25, default_angle_step=1.98,
        notes="cone simulation of 18 Oct 2026: angle_range 40, loc 0, SNR 0.1; 5 proteins x 5 groups of 100 "
              "(its wedge-mask.mrc as read fails the mask test, swapped 0-2 it equals 00.mrc: Run_cone-mask-check_2026-10-18_11am)"),

    "cone40_loc10": SimulatedSpec(
        name="cone40_loc10",
        root=f"{PROJECT_DATA}/subtomograms_40_degrees_cone_loc_10/30/0.1",
        clusters=[0, 1, 2, 3, 4], groups=[0, 1, 2, 3, 4], box=91,
        mask_mode="shared", mask_path=WEDGE_MASK, gt_mirror_axis0=True,
        default_gpu_batch=5, default_particles=100, default_B=25, default_angle_step=1.98,
        notes="cone simulation of 24 Oct 2026: angle_range 40, loc 10, SNR 0.1; 5 proteins x 5 groups of 100"),

    # The SNR 0.01 versions: separate simulations (own poses and shifts) of the same five proteins (ground-truth maps identical to
    # the 0.1 sets'); wedge voxels identical to the 0.1 sets' wedge-mask.mrc (header only differs), so the shared mask is used as
    # for the 0.1 sets. Mirror and the decoding of the stored angles are assumed to be those of the 0.1 sets (same generator);
    # check them with the true-pose test before using the truth.
    "cone10_loc10_snr001": SimulatedSpec(
        name="cone10_loc10_snr001",
        root=f"{PROJECT_DATA}/subtomograms_10_degrees_cone_loc_10/30/0.01",
        clusters=[0, 1, 2, 3, 4], groups=[0, 1, 2, 3, 4], box=91,
        mask_mode="shared", mask_path=WEDGE_MASK, gt_mirror_axis0=True,
        default_gpu_batch=5, default_particles=100, default_B=25, default_angle_step=1.98,
        notes="cone simulation: angle_range 10, loc 10, SNR 0.01; 5 proteins x 5 groups of 100"),

    "cone40_loc10_snr001": SimulatedSpec(
        name="cone40_loc10_snr001",
        root=f"{PROJECT_DATA}/subtomograms_40_degrees_cone_loc_10/30/0.01",
        clusters=[0, 1, 2, 3, 4], groups=[0, 1, 2, 3, 4], box=91,
        mask_mode="shared", mask_path=WEDGE_MASK, gt_mirror_axis0=True,
        default_gpu_batch=5, default_particles=100, default_B=25, default_angle_step=1.98,
        notes="cone simulation: angle_range 40, loc 10, SNR 0.01; 5 proteins x 5 groups of 100"),

    # The shifted sets in the source data folder: shifts only (0 degrees) and rotations plus shifts (20 degrees). The meaning of
    # loc and of the angles was measured, not assumed; loc per component in [-4.55, 4.55] (loc_proportion 10 of the 91 box,
    # halved); 5 proteins x 2 groups of 100.
    "0deg_loc10": SimulatedSpec(
        name="0deg_loc10",
        root=f"{DATA_ROOT}/subtomograms_0_degrees_loc_10/30/0.1",
        clusters=[0, 1, 2, 3, 4], groups=[0, 1], box=91,
        mask_mode="shared", mask_path=WEDGE_MASK, gt_mirror_axis0=True,
        default_gpu_batch=5, default_particles=100, default_B=25, default_angle_step=1.98,
        notes="no rotation, shifts only (loc); 1FNT, 1BXR, 1QO1, 2GHO, 2IDB x 2 groups of 100"),

    "20deg_loc10": SimulatedSpec(
        name="20deg_loc10",
        root=f"{DATA_ROOT}/subtomograms_20_degrees_loc_10/30/0.1",
        clusters=[0, 1, 2, 3, 4], groups=[0, 1], box=91,
        mask_mode="shared", mask_path=WEDGE_MASK, gt_mirror_axis0=True,
        default_gpu_batch=5, default_particles=100, default_B=25, default_angle_step=1.98,
        notes="rotations up to 20 deg and shifts (loc); 1FNT, 1BXR, 1QO1, 2GHO, 2IDB x 2 groups of 100"),

    "groel": GroELSpec(
        name="groel",
        root=f"{DATA_ROOT}/GroEL",
        clusters=[0, 1], groups=[], box=32,
        mask_mode="per_particle", mask_path=None,
        has_gt_poses=False,
        # 32^3 is ~23x fewer voxels than 91^3, so a much larger GPU batch fits.
        default_gpu_batch=40, default_particles=200,
        # Only 17 shells exist at 32^3, so the 91^3 default of B=25 is impossible
        # (np.random.choice without replacement raises). 10 leaves real retry variation.
        default_B=10,
        # angle_step is a probe DISTANCE, and what matters is how far it moves the
        # outermost voxel: r_max * theta. At 91^3 that is 45.5 * 0.03456 rad = 1.57
        # voxels, which is the informative scale for the finite difference. At
        # 32^3, r_max = 16, so the same 1.57-voxel displacement needs
        # 1.57/16 = 0.0981 rad = 5.6 deg. Using 1.98 here would probe sub-voxel,
        # where the finite difference is noise.
        default_angle_step=5.6,
        notes="label 0 = GroEL_ES (572), label 1 = GroEL (214); no ground-truth poses"),
}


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
