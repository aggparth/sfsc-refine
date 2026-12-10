"""Rotation matrices from Euler angles and the particle rotation geometry of the TomoMiner code base.

`rotation_matrix_axis(dim, theta)` is the rotation about array axis `dim` (0, 1 or 2) by `theta` radians (left-handed system,
clockwise rotation; axes numbered from 0). `rotation_matrix_zyz(ang)` composes (phi, theta, psi) as Rz(phi) Ry(theta) Rz(psi) and
returns the transpose (the original MATLAB tformarray uses right matrix multiplication). `rotateTomominer(v, ...)` rotates a volume
by an angle triple or a matrix `rm` about its centre (c1, c2 default to (shape - 1) / 2; `loc_r` shifts one centre), by order-1
affine interpolation with zero fill by default: output(o) = input(rm (o - c2) + c1).

Was: rotation_util.py.
"""
import numpy as N
import scipy.ndimage as SN
import math

def rotation_matrix_axis(dim, theta):
    # following are left handed system (clockwise rotation)
    # IMPORTANT: different to MATLAB version, this dim starts from 0, instead of 1
    if dim == 0:        # x-axis
        rm = N.array(  [[1.0, 0.0, 0.0], [0.0, math.cos(theta), -math.sin(theta)], [0.0, math.sin(theta), math.cos(theta)]]  )
    elif dim == 1:    # y-axis
        rm = N.array(  [[math.cos(theta), 0.0, math.sin(theta)], [0.0, 1.0, 0.0], [-math.sin(theta), 0.0, math.cos(theta)]]  )
    elif dim == 2:        # z-axis
        rm = N.array(  [[math.cos(theta), -math.sin(theta), 0.0], [math.sin(theta), math.cos(theta), 0.0], [0.0, 0.0, 1.0]]  )
    else:
        raise ValueError(f"dim must be 0, 1 or 2, not {dim}")
    
    return rm

def rotation_matrix_zyz(ang):
    phi = ang[0];       theta = ang[1];     psi_t = ang[2];
    
    a1 = rotation_matrix_axis(2, psi_t)       # first rotate about z axis for angle psi_t
    a2 = rotation_matrix_axis(1, theta)
    a3 = rotation_matrix_axis(2, phi)
    
    rm = a3.dot(a2).dot(a1)      # for matrix left multiplication
    rm = rm.transpose()       # note: transform because tformarray use right matrix multiplication

    return rm

def rotateTomominer(v, angle=None, rm=None, c1=None, c2=None, loc_r=None, siz2=None, default_val=float('0'), rotation="regular"):
    if angle is not None:
        assert      rm is None
        angle = N.array(angle, dtype=N.float32).flatten()
        rm = rotation_matrix_zyz(angle)

    if rm is None:      rm = N.eye(v.ndim)

    siz1 = N.array(v.shape, dtype=N.float64)
    c1 = ((siz1 - 1) / 2.0) if c1 is None else N.array(c1, dtype=N.float64).flatten()
    siz2 = siz1 if siz2 is None else N.array(siz2, dtype=N.float64)
    c2 = ((siz2 - 1) / 2.0) if c2 is None else N.array(c2, dtype=N.float64).flatten()
    if loc_r is not None:
        loc_r = N.array(loc_r, dtype=N.float32).flatten()
        assert  loc_r.shape == (3,)
        if rotation=="regular":
            c2 += loc_r
        elif rotation=="anti":
            c1 += loc_r
    
    
    offset = -rm.dot(c2) + c1

    vr = SN.affine_transform(
        input=v,
        matrix=rm,
        offset=offset,
        output_shape=tuple(siz2.astype(N.int32)),
        order=1,
        mode='constant',
        cval=default_val,
        prefilter=True
    )
    # vr = SN.affine_transform(input=v, matrix=rm, offset=c, output_shape=siz2.astype(N.int32), cval=default_val)          # note: output_shape need to be integers, otherwise N.zeros will raise a warning
        
    return vr

