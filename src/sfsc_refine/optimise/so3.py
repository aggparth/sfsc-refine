"""Exponential map of so(3) (cupy): rotation vectors to rotation matrices, with the skew-symmetric map it uses.

  skew_symmetric(w)   rotation vectors (N, 3) -> skew-symmetric matrices (N, 3, 3)
  so3_exp_map(w)      Rodrigues' formula R = I + sin(theta) K + (1 - cos(theta)) K^2 with theta = |w| and K the skew-symmetric
                      matrix of w / theta; for theta < 1e-7 the first-order form R = I + [w]x is used. (N, 3) -> (N, 3, 3)

Was: lie_algebra_utils.py.
"""
import cupy as cp

def skew_symmetric(w):
    """
    Convert a vector w (N, 3) to a skew-symmetric matrix (N, 3, 3).
    """
    N = w.shape[0]
    zero = cp.zeros(N, dtype=w.dtype)
    
    # w is (N, 3) -> w[:, 0], w[:, 1], w[:, 2]
    # Matrix:
    # [[ 0, -w2,  w1],
    #  [ w2,  0, -w0],
    #  [-w1, w0,   0]]
    
    wx = w[:, 0]
    wy = w[:, 1]
    wz = w[:, 2]
    
    # Stack rows
    row0 = cp.stack([zero, -wz, wy], axis=1)
    row1 = cp.stack([wz, zero, -wx], axis=1)
    row2 = cp.stack([-wy, wx, zero], axis=1)
    
    return cp.stack([row0, row1, row2], axis=1)

def so3_exp_map(w):
    """
    Exponential map from so(3) (vectors in R^3) to SO(3) (Rotation matrices).
    Uses Rodrigues' rotation formula.
    
    Args:
        w (cp.ndarray): (N, 3) array of rotation vectors (axis * angle).
        
    Returns:
        cp.ndarray: (N, 3, 3) array of rotation matrices.
    """
    theta = cp.linalg.norm(w, axis=1, keepdims=True) # (N, 1)
    
    # Handle small angles to avoid division by zero
    # For theta ~ 0, exp(w^) approx I + w^
    
    eps = 1e-7
    small_angle_mask = (theta < eps).flatten()
    
    # Normalize axis
    # For safe division, replace small theta with 1.0 temporarily
    safe_theta = cp.where(theta < eps, 1.0, theta)
    axis = w / safe_theta
    
    K = skew_symmetric(axis) # (N, 3, 3)
    I = cp.eye(3, dtype=w.dtype)[None, :, :] # (1, 3, 3)
    
    # Rodrigues' formula: R = I + sin(theta)K + (1 - cos(theta))K^2
    
    # Expand theta for broadcasting
    t = theta[..., None] # (N, 1, 1)
    
    R = I + cp.sin(t) * K + (1.0 - cp.cos(t)) * (K @ K)
    
    # Small angles (theta < eps): the first-order expansion R ~ I + [w]x, which keeps a useful derivative (R = I would not).
    
    if small_angle_mask.any():
        K_small = skew_symmetric(w[small_angle_mask])
        R[small_angle_mask] = I[0] + K_small
        
    return R


