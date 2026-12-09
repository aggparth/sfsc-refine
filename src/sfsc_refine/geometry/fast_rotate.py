"""Thread-parallel version of fsc.volume.rotate_volume.

`rotate_volume` computes the same arithmetic as fsc.volume.rotate_volume: the sample points pts = H g + c of every voxel, the
order-3 spline coefficients (unless given) and one scipy.ndimage.map_coordinates call on all points. Each output voxel
depends only on its own point and the coefficients, so map_coordinates on consecutive chunks of the same points, in threads
(SciPy releases the GIL there), returns the same numbers bit for bit. The registration of the K checks (between halves) spends
~80 % of its time in this function (47 s per check at box 91, 38 s of it in map_coordinates).

Use: with fast_rotate.patched(fm): ... -- inside the block, fm.rotate_volume is this function (so register_rotation and
every other caller in fsc.volume and fsc.register use it); afterwards the original function is back.

Was: fast_rotate.py.
"""
import contextlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter

WORKERS = 8                       # threads per call (3.2x faster than one thread at box 91, measured on a 64-core machine)
_POOL = None


def _pool():
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(WORKERS)
    return _POOL


def rotate_volume(vol, H, order=3, coeffs=None):
    """fsc.volume.rotate_volume, the same arithmetic, map_coordinates over WORKERS chunks of the points."""
    D = vol.shape[0]
    c = (D - 1) / 2.0
    g = np.indices(vol.shape, dtype=float).reshape(3, -1) - c
    pts = H @ g + c
    if order > 1 and coeffs is None:
        coeffs = spline_filter(vol, order=order)
    src = coeffs if order > 1 else vol
    n = pts.shape[1]
    cuts = np.linspace(0, n, WORKERS + 1).astype(int)
    out = np.empty(n, dtype=src.dtype)            # map_coordinates' default output dtype is its input's

    def job(k):
        out[cuts[k]:cuts[k + 1]] = map_coordinates(src, pts[:, cuts[k]:cuts[k + 1]], order=order, prefilter=False, mode="constant")
    list(_pool().map(job, range(WORKERS)))
    return out.reshape(vol.shape)


@contextlib.contextmanager
def patched(fm):
    """fm.rotate_volume -> this module's rotate_volume inside the block (the module attribute only)."""
    orig = fm.rotate_volume
    fm.rotate_volume = rotate_volume
    try:
        yield
    finally:
        fm.rotate_volume = orig
