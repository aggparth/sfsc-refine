#!/usr/bin/env python3
"""Shell cutoff K chosen from the data: the half-map FSC of the even and odd particles at the current poses.

K(R) is the last shell before the first shell at which the FSC (Fourier shell correlation) between the wedge-weighted averages of
the even and odd particles at poses R falls below 0.143 (`fsc.wedge_average.wedge_average`, `fsc.halfmap.fsc_curve`; the last
shell if it never falls), never below K_MIN = 5. It needs no true poses.

  k_of(P, mask, R)       (K, FSC curve) for particles P (n, D, D, D), the wedge mask and poses R (n, 3, 3); the even and odd
                         subsets are the particles at positions 0, 2, ... and 1, 3, ...; the FSC uses the soft sphere of
                         `fsc.halfmap`

Was: c1b_cutoff_datadriven.py.
"""

import numpy as np

from sfsc_refine.fsc import wedge_average as fa                  # first: it reconfigures stdout to line buffering on import
from sfsc_refine.fsc import halfmap as hs

K_MIN = 5
SPHERES = {}        # the soft sphere of each box size, built once


def k_of(P, mask, R):
    D = P.shape[-1]
    if D not in SPHERES:
        SPHERES[D] = hs.soft_sphere(D)
    n = len(P)
    ev = fa.wedge_average(P, mask, R, np.arange(0, n, 2))
    od = fa.wedge_average(P, mask, R, np.arange(1, n, 2))
    f, r143, _ = hs.fsc_curve(ev, od, SPHERES[D])
    return max(int(r143), K_MIN), np.asarray(f)
