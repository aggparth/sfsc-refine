#!/usr/bin/env python3
"""Fourier cropping of a particle volume to a smaller box that still holds shells 1-K (used by `optimise.passes`, crop_margin).

Crop (`crop_volume`): the centred transform (frequency 0 at index D // 2: fftshift(fftn(ifftshift(p)))) is cut to its central D'^3
and inverted the same way, times (D'/D)^3. With D and D' odd the box centre stays the rotation centre (D' - 1)/2 and shell k is
the same frequency (the voxel grows by D/D'). Shifts scale with the box: tau' = tau D'/D voxels. The wedge masks are built in
Fourier index units (geometry.wedge_masks.WedgeMasks), so they are the same at any box. The soft sphere
(shell_sfsc.soft_sphere: radius 0.9 D/2, raised-cosine edge of 4 voxels) does not scale by itself; `optimise.passes` gives it an
edge of 4 D'/D voxels on the cropped box (the same physical sphere).

Differences to expect in principle: the sphere multiplies in real space, so shells 1-K after it depend on content above K (cut by
the crop); and the cubic B-spline on the 2x grid (os2o3) is less exact for content nearer the cropped box's Nyquist.

Was: crop_check.py.
"""

import numpy as np


def crop_volume(p, Dp):
    """Central Dp^3 of the centred transform of p (odd sizes), back to real space, times (Dp/D)^3."""
    D = p.shape[-1]
    assert D % 2 and Dp % 2 and Dp <= D, (D, Dp)
    F = np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(p)))
    a = D // 2 - Dp // 2
    G = F[a:a + Dp, a:a + Dp, a:a + Dp]
    v = np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(G)))
    return np.real(v) * (Dp / D) ** 3
