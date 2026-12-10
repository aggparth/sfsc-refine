"""GPU test of the planner's memory model (sfsc_refine.plan.footprint) against measured peaks.

With a calibration file for this GPU model (src/sfsc_refine/memory_calibration/<model>.json, made by
tests/gpu/calibrate_memory.py on it), the model's estimate for three cases outside the calibration grid (box 33; gpu with 24 particles, gradient batch 4; stream with
evaluation batch 15, gradient batch 2, with and without weight volumes) is checked against the peak of CuPy's memory pool
measured the same way as in the calibration: within 15 % (gpu, stream), or, with weight volumes, not below the measured peak
and at most 25 % above it (its fit is lifted to an upper bound of the grid, and an overestimate only costs batch size). The
planner's margin is 10 % (20 % on WSL2); a failure means the calibration is stale or the model's form is wrong. Skipped without
CuPy, a CUDA device or a calibration file for this GPU model (a GPU without one gets the most cautious calibrated values, which
are not a measurement of it).
"""
import os
import sys

import pytest

cp = pytest.importorskip("cupy")
try:
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("no CUDA device", allow_module_level=True)
except Exception:                                            # no driver
    pytest.skip("no CUDA device", allow_module_level=True)

from sfsc_refine import plan as pl                           # noqa: E402

GPU_NAME = cp.cuda.runtime.getDeviceProperties(0)["name"]
GPU_NAME = GPU_NAME.decode() if isinstance(GPU_NAME, bytes) else GPU_NAME
if not os.path.exists(pl.calibration_file(GPU_NAME)):
    pytest.skip(f"no memory calibration for {GPU_NAME} (run tests/gpu/calibrate_memory.py)", allow_module_level=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrate_memory as cm                                # noqa: E402

CASES = [
    dict(code="gpu", D=33, n=24, gbatch=4),
    dict(code="stream", D=33, n=40, gbatch=2, sbatch=15),
    dict(code="stream", D=33, n=40, gbatch=2, sbatch=15, wvol=True),
]


@pytest.fixture(scope="module")
def peak():
    p = cm.PeakPool(cp)
    yield p
    p.close()


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c['code']}{'-wvol' if c.get('wvol') else ''}")
def test_footprint_matches_the_measured_peak(peak, case):
    c = dict(case)
    code, D, n, g = c.pop("code"), c.pop("D"), c.pop("n"), c.pop("gbatch")
    measured = cm.measure(peak, code, D, n, g, **c)
    est = pl.footprint(code, n, D, gbatch=g, sbatch=c.get("sbatch", 40), wvol_box=D - 1 if c.get("wvol") else None,
                       m=pl.model(GPU_NAME))
    msg = f"estimate {est / 2 ** 20:.1f} MiB, measured {measured / 2 ** 20:.1f} MiB"
    if c.get("wvol"):
        assert measured <= est <= 1.25 * measured, msg
    else:
        assert abs(est - measured) <= 0.15 * measured, msg
