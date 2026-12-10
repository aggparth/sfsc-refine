"""GPU regression cases (step 6: run only when the GPU is free). Same form as tests/cpu/golden_cases.py; values are produced
from the research code on the GPU, then compared within the tolerances of the original GPU tests (the GPU adds in a varying
order, so two runs of the same code differ in the last digits)."""
import numpy as np

from golden_cases import rots, vol, wedge_mask

CASES = {}


def case(f):
    CASES[f.__name__] = f
    return f


@case
def wedge_average_and_k_rule(M):
    fa = M("sfsc_refine.fsc.wedge_average")
    c1b = M("sfsc_refine.k_selection.cutoff")
    c1b.SPHERES.clear()
    truth = vol(15, 40, sigma=1.2)
    R = rots(8, 41)
    rng = np.random.default_rng(42)
    oc = M("sfsc_refine.objective.shell_sfsc")
    P = np.stack([oc.rotate_volume(truth, r.T) + 0.05 * rng.standard_normal((15, 15, 15)) for r in R])
    m = wedge_mask(15)
    k, f = c1b.k_of(P, m, R)
    return dict(ev=fa.wedge_average(P, m, R, np.arange(0, 8, 2)), sm=fa.wedge_average(P, m, R, np.arange(8), how="sum"), k=k, f=f)


