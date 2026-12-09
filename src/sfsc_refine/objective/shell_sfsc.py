#!/usr/bin/env python3
"""Shell-wise SFSC evaluation and the numerical helpers shared across the package (imported as `oc`).

The module holds the definition of the SFSC objective and the small tools every stage of the pipeline needs around it. It is used
by the optimiser (`objective.fast`, `objective.gpu`, `objective.stream` build on `ShellSFSC`, `soft_sphere`, `angle_deg`), by the
rotation code (`geometry.interp_rotation`), and by the pipelines, data preparation, FSC (Fourier shell correlation) and RELION
helpers (`run_folder`, `write_provenance`, `dump`, `load`, `random_rotations`, `rotate_set`, ...).

Definitions (Singla et al. 2021, Eqs. 4-9, as implemented in `objective.sfsc_sums`): for each Fourier voxel xi, with binary masks
M_i (rotated wedge, >= 0.5),

    Mhat = sum_i M_i            mu = sum_i M_i F_i / Mhat
    var  = (sum_i M_i |F_i|^2 - Mhat |mu|^2) / (Mhat - 1)

and per shell r (voxels with |rad - r| <= 0.5 and Mhat >= 2)

    A_r = sum Mhat |mu|^2       B_r = sum var
    eta_r = A_r / B_r           zeta_r = eta_r / (2 + eta_r)

SFSC = sum_r zeta_r over r = 0 .. floor(D/2). Shell 0 is the single DC voxel.

Contents
  ShellSFSC          the sums sum_v, prod_sum_v, mask_sum over particles (`sums`, `contrib`, `swap`) and the per-shell A, B, eta,
                     zeta (`shells`, `evaluate`); `sums(weighted=True)` uses the masks as weights w in [0, 1] (soft masks): sum_v
                     = sum w F, prod = sum w |F|^2, mask_sum = sum w, which equals the binary rule for w in {0, 1}
  rotate_volume, rotate_mask, rotate_set   rotation of particles and wedge masks (see Options below)
  soft_sphere        real-space soft sphere
  random_rotations, angle_deg   rotation utilities
  load               the particles and mask of a simulated data set (SUITE: "10deg", "40deg")
  run_folder, write_provenance, write_arm_provenance, dump, NpEncoder
                     run output: a new run folder with its logs folder, provenance records (of the run folder, and of each
                     invocation in an arm folder), atomic JSON
  checks_fingerprint   hash of this module (CHECK_FILES), recorded in provenance

Options
Evaluation-level (need re-evaluating the volumes):
  edge    (argument of rotate_volume / rotate_set) how affine_transform fills output voxels whose source lies outside the input
          grid:
            constant       cval=0, no interpolation past the edge (default)
            nearest        replicate the edge voxel
            grid-constant  pad with 0 and interpolate across the edge
            bgmean         constant, cval = mean of the particle's 8 corner voxels
  sphere  (argument of ShellSFSC.sums / evaluate) None, or the array of soft_sphere(D, start_frac): 1 inside
          start_frac * D/2, then a raised-cosine fall; applied to every particle after rotation, before the FFT.
Summation-level (applied afterwards to the stored per-shell zeta_r):
  shells  which r are summed, e.g. range(1, 46) to exclude DC.

Was: objective_checks.py.
"""
import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.ndimage as SN
from scipy.spatial.transform import Rotation
from sfsc_refine import config


# Files fingerprinted with a run's provenance (checks_fingerprint), in addition to utils.run_folder.code_fingerprint(), which
# covers the optimiser's modules.
CHECK_FILES = ["objective/shell_sfsc.py"]


def checks_fingerprint(extra_files=()):
    h = hashlib.sha256()
    for name in list(CHECK_FILES) + list(extra_files):
        h.update(name.encode())
        with open(config.PACKAGE_ROOT / name, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Rotations
# ---------------------------------------------------------------------------
def random_rotations(rng, n, deg):
    """n rotations by exactly `deg` degrees about independent uniform axes."""
    ax = rng.normal(size=(n, 3))
    ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    return Rotation.from_rotvec(ax * math.radians(deg)).as_matrix(), ax


def angle_deg(R):
    R = np.asarray(R)
    tr = np.trace(R, axis1=-2, axis2=-1)
    return np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))


def corner_mean(v):
    return float(np.mean([v[0, 0, 0], v[0, 0, -1], v[0, -1, 0], v[0, -1, -1],
                          v[-1, 0, 0], v[-1, 0, -1], v[-1, -1, 0], v[-1, -1, -1]]))


def rotate_volume(v, R, edge="constant"):
    """Same geometry and call as geometry.rotation.rotateTomominer with loc_r=None:
    output(o) = input(R @ (o - c) + c), c = (D-1)/2, order 1."""
    siz = np.array(v.shape, dtype=np.float64)
    c1 = (siz - 1) / 2.0
    c2 = (siz - 1) / 2.0
    offset = -R.dot(c2) + c1
    if edge == "constant":
        mode, cval = "constant", 0.0
    elif edge == "bgmean":
        mode, cval = "constant", corner_mean(v)
    elif edge in ("nearest", "grid-constant"):
        mode, cval = edge, 0.0
    else:
        raise ValueError(f"unknown edge mode {edge!r}")
    return SN.affine_transform(input=v, matrix=R, offset=offset,
                               output_shape=tuple(siz.astype(np.int32)),
                               order=1, mode=mode, cval=cval, prefilter=True)


def rotate_mask(m, R):
    """Exactly what rotate_particles_parallel_lie does to a mask: rotate with
    zero fill, min-max normalise, threshold at 0.5.

    A mask is a Fourier-space volume with the zero frequency at index D//2
    (fftshift). For odd D that is the volume centre (D-1)/2 that rotateTomominer
    uses, and the call is unchanged. For even D (for example 32^3 boxes) the mask is
    turned about D//2 instead, else it would be misplaced by half a voxel."""
    from sfsc_refine.geometry.rotation import rotateTomominer
    D = np.array(m.shape)
    if (D % 2 == 0).any():
        rm = rotateTomominer(m, rm=R, default_val=0, c1=D // 2, c2=D // 2)
    else:
        rm = rotateTomominer(m, rm=R, default_val=0)
    rm = (rm - rm.min()) / (rm.max() - rm.min() + 1e-8)
    return (rm >= 0.5).astype(np.int8)


def pool_size(njobs):
    """The thread-pool size: njobs, or the environment variable SFSC_NJOBS when it is set (a job runner can set it to limit the
    threads of concurrent alignment jobs, so that RELION and EMAN2 keep enough cores). Unset: njobs."""
    v = os.environ.get("SFSC_NJOBS")
    return int(v) if v else njobs


def rotate_set(P, mask, Rs, edge="constant", njobs=32, masks=None):
    """Rotate every particle by its own R.  `mask` is the shared wedge mask, or
    pass per-particle `masks`.  Returns (rotated particles, rotated masks)."""
    njobs = pool_size(njobs)
    n = len(P)
    outP = np.empty((n,) + P[0].shape, dtype=P[0].dtype)
    outM = np.empty((n,) + P[0].shape, dtype=np.int8)

    def one(i):
        outP[i] = rotate_volume(P[i], Rs[i], edge)
        outM[i] = rotate_mask(mask if masks is None else masks[i], Rs[i])

    with ThreadPoolExecutor(max_workers=njobs) as ex:
        list(ex.map(one, range(n)))
    return outP, outM


# ---------------------------------------------------------------------------
# Real-space soft sphere
# ---------------------------------------------------------------------------
def soft_sphere(D, start_frac, width_vox=4.0):
    """1 inside start_frac * D/2, raised-cosine fall to 0 over width_vox."""
    c = (D - 1) / 2.0
    g = np.arange(D) - c
    r = np.sqrt(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2)
    r0 = start_frac * D / 2.0
    t = np.clip((r - r0) / width_vox, 0, 1)
    return (0.5 + 0.5 * np.cos(np.pi * t)).astype(np.float64)


# ---------------------------------------------------------------------------
# SFSC, per shell
# ---------------------------------------------------------------------------
class ShellSFSC:
    """Accumulates sum_v, prod_sum_v and mask_sum (float64 FFT, fftshift,
    mask >= 0.5, batches of gpu_batch_size), then returns per-shell
    A_r, B_r, eta_r and zeta_r in float64."""

    def __init__(self, D, gpu_batch_size=5):
        import cupy as cp
        self.cp = cp
        self.D = D
        self.bs = gpu_batch_size
        c = D // 2
        g = np.arange(D) - c
        # rad is computed in float32 and a shell selects |rad - r| <= 0.5, as in objective.sfsc_sums.
        rad = np.sqrt((g[:, None, None] ** 2 + g[None, :, None] ** 2
                       + g[None, None, :] ** 2).astype(np.float32))
        self.n_shells = D // 2 + 1
        idx = np.full((D, D, D), -1, dtype=np.int64)
        for r in range(self.n_shells):
            idx[np.abs(rad - r) <= 0.5] = r
        self.shell_idx = cp.asarray(idx)

    def sums(self, P, M, sphere=None, weighted=False):
        """weighted=False: masks are thresholded at 0.5 (the optimiser's rule).
        weighted=True: masks are used as weights w in [0,1] (geometry.wedge_masks
        'soft'): sum_v = sum w F, prod = sum w |F|^2, mask_sum = sum w.  For
        w in {0,1} the two agree."""
        cp = self.cp
        D = self.D
        sum_v = cp.zeros((D, D, D), dtype=cp.complex128)
        prod = cp.zeros((D, D, D), dtype=cp.float64)
        msum = cp.zeros((D, D, D), dtype=cp.float64 if weighted else cp.int32)
        sph = None if sphere is None else cp.asarray(sphere)
        for s in range(0, len(P), self.bs):
            p = cp.asarray(P[s:s + self.bs], dtype=cp.float64)
            if sph is not None:
                p = p * sph[None]
            m = cp.asarray(M[s:s + self.bs])
            v = cp.fft.fftshift(cp.fft.fftn(p, axes=(-3, -2, -1)), axes=(-3, -2, -1))
            if weighted:
                w = m.astype(cp.float64)
                sum_v += cp.sum(v * w, axis=0)
                prod += cp.sum((cp.abs(v) ** 2) * w, axis=0)
                msum += cp.sum(w, axis=0)
                del w
            else:
                mb = m >= 0.5
                v[~mb] = 0.0
                sum_v += cp.sum(v, axis=0)
                prod += cp.sum(cp.abs(v) ** 2, axis=0, dtype=cp.float64)
                msum += cp.sum(mb, axis=0)
                del mb
            del p, m, v
        return dict(sum_v=sum_v, prod_sum_v=prod, mask_sum=msum)

    def contrib(self, p, m, sphere=None, weighted=False):
        """One particle's terms in sum_v / prod_sum_v / mask_sum, so a single
        particle can be swapped in and out of precomputed sums."""
        cp = self.cp
        x = cp.asarray(p, dtype=cp.float64)
        if sphere is not None:
            x = x * cp.asarray(sphere)
        v = cp.fft.fftshift(cp.fft.fftn(x))
        if weighted:
            w = cp.asarray(m, dtype=cp.float64)
            return dict(sum_v=v * w, prod_sum_v=(cp.abs(v) ** 2) * w, mask_sum=w)
        mb = cp.asarray(m) >= 0.5
        v[~mb] = 0.0
        return dict(sum_v=v, prod_sum_v=cp.abs(v) ** 2, mask_sum=mb.astype(cp.int32))

    @staticmethod
    def swap(res, old, new):
        return {k: res[k] - old[k] + new[k] for k in res}

    def shells(self, res):
        cp = self.cp
        sv, ps, ms = res["sum_v"], res["prod_sum_v"], res["mask_sum"]
        ok = ms >= 2
        msf = ms.astype(cp.float64)
        mu = cp.where(ms > 0, sv / cp.where(ms > 0, msf, 1.0), 0)
        a2 = (mu * cp.conj(mu)).real
        var = cp.where(ok, (ps - msf * a2) / cp.where(ok, msf - 1, 1.0), 0.0)
        sig = cp.where(ok, msf * a2, 0.0)
        sel = ok & (self.shell_idx >= 0)
        idx = self.shell_idx[sel]
        A = cp.bincount(idx, weights=sig[sel], minlength=self.n_shells)
        B = cp.bincount(idx, weights=var[sel], minlength=self.n_shells)
        A, B = cp.asnumpy(A), cp.asnumpy(B)
        eta = np.where(B > 0, A / np.where(B > 0, B, 1.0), 0.0)
        zeta = eta / (2.0 + eta)
        return dict(A=A, B=B, eta=eta, zeta=zeta)

    def reference_total(self, res):
        """The optimiser's own number, via objective.sfsc_sums (float32 per shell)."""
        from sfsc_refine.objective.sfsc_sums import sfscFromSumProd_gpu
        cp = self.cp
        _, fsc = sfscFromSumProd_gpu(dict(res), ret_fsc=True)
        return float(cp.sum(cp.from_dlpack(fsc)).item())

    def evaluate(self, P, M, sphere=None, reference=False, weighted=False):
        res = self.sums(P, M, sphere, weighted=weighted)
        out = self.shells(res)
        if reference:
            out["reference_total"] = self.reference_total(res)
        del res
        self.cp.get_default_memory_pool().free_all_blocks()
        return out


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
SUITE = {"10deg": dict(cluster=0, group=0), "40deg": dict(cluster=4, group=0)}


def load(dataset, n=100):
    from sfsc_refine.io import datasets as dataset_specs
    from sfsc_refine.io.mrc import READ_mrc
    spec = dataset_specs.get(dataset)
    s = SUITE[dataset]
    parts, _, ids = spec.load(s["cluster"], s["group"], n)
    P = np.array(parts)
    mask = READ_mrc(spec.mask_path)
    return spec, P, mask, ids


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def run_folder(label, scratch=None):
    """A new run folder under RESULTS_HOME, named from the label, the date and the hour
    (utils.run_folder.run_folder_name), never reused, and the matching logs folder under LOGS_HOME.
    `scratch` redirects both into a throwaway directory for smoke tests, so the results tree
    only ever holds real runs."""
    from sfsc_refine.utils import run_folder as benchmark
    from pathlib import Path
    if scratch:
        res = Path(scratch) / label
        res.mkdir(parents=True, exist_ok=True)
        return res, res
    base = benchmark.run_folder_name([], label=label)
    # the mkdir itself claims the name (it fails if the folder exists), so two jobs started in the same second take different
    # folders; an exists-then-mkdir check would let both pick one name and the second would fail
    for cand in [base] + [f"{base}_{c}" for c in "bcdefghijklmnopqrstuvwxyz"]:
        res = benchmark.RESULTS_HOME / cand
        try:
            res.mkdir(parents=True)
        except FileExistsError:
            continue
        logs = benchmark.LOGS_HOME / cand
        logs.mkdir(parents=True, exist_ok=True)
        return res, logs
    raise RuntimeError(f"no free run folder name for {base}")


def write_provenance(outdir, extra_files=(), extra=None, name="provenance.json"):
    from sfsc_refine.utils import run_folder as benchmark
    from sfsc_refine.utils import provenance as provenance
    ctx = dict(code_fingerprint=benchmark.code_fingerprint(),
               checks_fingerprint=checks_fingerprint(extra_files),
               checks_files=list(CHECK_FILES) + list(extra_files))
    if extra:
        ctx.update(extra)
    return provenance.write(os.path.join(outdir, name), extra=ctx)


def write_arm_provenance(arm_dir, extra_files=(), extra=None):
    """The provenance of one invocation working in an arm folder (<set>/<half>/<method>): provenance.json the first time,
    provenance_resume<k>.json for each later invocation in the same folder (an unfinished arm resumed from its checkpoint or run
    again). A run folder's own provenance.json records only --init; arms are added later by --resume, possibly at other commits,
    so each invocation records its own."""
    k, name = 0, "provenance.json"
    while os.path.exists(os.path.join(arm_dir, name)):
        k += 1
        name = f"provenance_resume{k}.json"
    write_provenance(arm_dir, extra_files, extra, name=name)
    return name


class NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def dump(path, obj):
    """Write `obj` as JSON (indent 1, NpEncoder) atomically: to a temporary file in the same folder, flushed to disk, then
    renamed over `path`, so a crash leaves the old or the new file, never a truncated one."""
    import os
    path = str(path)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, cls=NpEncoder)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
