"""Particle preprocessing helpers.

`z_score_normalize(array)` returns (array - mean) / std. The module also re-exports everything from `sfsc_refine.io.mrc`.

Was: particle_util.py.
"""
import numpy as np
from sfsc_refine.io.mrc import *

def z_score_normalize(array):
    '''
    Return the z-score normalized array, i.e. (array - mean) / std
    '''
    mean = np.mean(array)
    std = np.std(array)
    return (array - mean) / std


    


