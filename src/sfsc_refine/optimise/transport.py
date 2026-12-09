"""Parallel transport on SO(3) (cupy), with the skew-symmetric map and the exponential map it uses.

  so3_parallel_transport(eta, xi)   Exp(eta/2) xi for a batch: transports the tangent vectors xi (N, 3), e.g. the first Adam
                                    moment, along the geodesic of the step eta (N, 3) (rotation vectors)
  so3_exp_map(w)                    Rodrigues' formula: rotation vectors (N, 3) -> rotation matrices (N, 3, 3)
  skew_symmetric(w)                 rotation vectors (N, 3) -> skew-symmetric matrices (N, 3, 3)
`optimise.so3` defines the same two maps (skew_symmetric, so3_exp_map); the optimisers import so3_exp_map from there and
so3_parallel_transport from here.

Was: optimization_utils.py.
"""
import cupy as cp

def skew_symmetric(w):
    """
    Convert a batch of 3D vectors to skew-symmetric matrices.
    Used to map from vector representation to Lie Algebra so(3).
    
    Args:
        w (cp.ndarray): (N, 3) batch of rotation vectors.
    Returns:
        cp.ndarray: (N, 3, 3) skew-symmetric matrices.
    """
    N = w.shape[0]
    zero = cp.zeros(N, dtype=w.dtype)
    wx, wy, wz = w[:, 0], w[:, 1], w[:, 2]
    
    # Skew-symmetric matrix construction
    # [[ 0, -wz, wy ],
    #  [ wz, 0, -wx ],
    #  [ -wy, wx, 0 ]]
    
    row0 = cp.stack([zero, -wz, wy], axis=1)
    row1 = cp.stack([wz, zero, -wx], axis=1)
    row2 = cp.stack([-wy, wx, zero], axis=1)
    
    return cp.stack([row0, row1, row2], axis=1)

def so3_exp_map(w):
    """
    Exponential map from Lie Algebra so(3) to Lie Group SO(3).
    Maps a tangent vector (rotation vector) to a rotation matrix via Rodrigues' formula.
    
    Args:
        w (cp.ndarray): (N, 3) rotation vectors.
    Returns:
        cp.ndarray: (N, 3, 3) rotation matrices.
    """
    theta = cp.linalg.norm(w, axis=1, keepdims=True)
    
    # Handle small angles to avoid division by zero
    eps = 1e-7
    small_angle_mask = (theta < eps).flatten()
    
    safe_theta = cp.where(theta < eps, 1.0, theta)
    axis = w / safe_theta
    
    K = skew_symmetric(axis)
    I = cp.eye(3, dtype=w.dtype)[None, :, :]
    
    # Rodrigues' formula: R = I + sin(theta)K + (1 - cos(theta))K^2
    t = theta[..., None]
    R = I + cp.sin(t) * K + (1.0 - cp.cos(t)) * (K @ K)
    
    # For very small angles, linear approximation R ~ I + K_w is numerically safer/sufficient
    if small_angle_mask.any():
        K_small = skew_symmetric(w[small_angle_mask])
        R[small_angle_mask] = I[0] + K_small
        
    return R


def so3_parallel_transport(eta, xi):
    """
    Parallel transport of a tangent vector `xi` along the geodesic defined by step `eta`.
    
    For the bi-invariant metric on SO(3), parallel transport corresponds to rotating
    the tangent vector by half the rotation step.
    
    P_{eta}(xi) = Exp(eta/2) * xi
    
    This is CRITICAL for Riemannian Adam: it ensures that momentum vectors from previous
    iterations (which live in T_{R_{k-1}}SO(3)) are correctly mapped to the current
    tangent space T_{R_k}SO(3) before being combined with the current gradient.
    
    Args:
        eta (cp.ndarray): (N, 3) Rotation step vector (tangent at starting point).
        xi (cp.ndarray): (N, 3) Tangent vector to transport (e.g., previous momentum).
        
    Returns:
        cp.ndarray: (N, 3) Transported vector in the new tangent space.
    """
    # Compute the rotation matrix for half the step
    R_half = so3_exp_map(eta / 2.0)
    
    # Rotate the vector xi. xi is (N, 3), R_half is (N, 3, 3).
    # We treat xi as a column vector for rotation: R * v
    # einsum: n i j, n j -> n i
    transported_xi = cp.einsum('nij,nj->ni', R_half, xi)
    
    return transported_xi

