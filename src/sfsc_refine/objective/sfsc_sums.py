"""Spectral signal-to-noise ratio (SSNR) and Fourier shell correlation (FSC) from the per-voxel sums, on the GPU.

Given the three sums that the objective accumulates over particles for every Fourier voxel xi (complex `sum_v` = sum_i w_i F_i,
`prod_sum_v` = sum_i w_i |F_i|^2, `mask_sum` = sum_i w_i, with w_i the particle's wedge mask or weight), the module computes the
per-shell SSNR (Singla et al. 2021) and the FSC it implies, in float64 (the FSC returned is a float32 torch tensor):

    mu  = sum_v / mask_sum                                  (voxels with mask_sum > 0)
    var = (prod_sum_v - mask_sum |mu|^2) / (mask_sum - 1)    (voxels with mask_sum >= 2, the threshold)
    SSNR_r = sum mask_sum |mu|^2 / sum var                   over the voxels of shell r: |rad - r| <= 0.5, with rad the
                                                             distance from the centre voxel (D // 2), mask_sum >= 2 and finite
    FSC_r  = SSNR_r / (SSNR_r + 2)

Shells are r = 0 .. floor(min(shape) / 2); a shell whose noise sum is not positive gets SSNR 0. Functions:
`ssnr_get_rad_gpu` (radial distance volume), `ssnr_to_fsc_gpu`, `ssnr_given_stat_gpu_shell_based` (tensors in) and
`sfscFromSumProd_gpu` (the dictionary of cupy arrays that `objective.shell_sfsc.ShellSFSC.sums` returns, in). The cupy arrays are
passed to torch through DLPack without copies.

Was: sfsc_util_gpu.py.
"""
import numpy as N
import gc
import torch
import cupy as cp


def ssnr_get_rad_gpu(shape, device):
    """
    Creates a 3D volume on the GPU where each voxel's value is its radial
    distance from the center of the volume.
    """
    d, h, w = shape
    center_d, center_h, center_w = d // 2, h // 2, w // 2
    d_coords = torch.arange(d, device=device) - center_d
    h_coords = torch.arange(h, device=device) - center_h
    w_coords = torch.arange(w, device=device) - center_w
    
    rad_sq = d_coords.view(-1, 1, 1)**2 + h_coords.view(1, -1, 1)**2 + w_coords.view(1, 1, -1)**2
    return torch.sqrt(rad_sq.float())

def ssnr_to_fsc_gpu(ssnr):
    """
    Converts a 1D tensor of SSNR values to FSC values.
    """
    return ssnr / (ssnr + 2)


def ssnr_given_stat_gpu_shell_based(sum_v, prod_sum, mask_sum, op=None):
    
    device = sum_v.device 
    op = {}
    
    if 'band_width_radius' not in op:
        op['band_width_radius'] = 1.0
    if 'mask_sum_threshold' not in op:
        op['mask_sum_threshold'] = 2.0
    else:
        op['mask_sum_threshold'] = N.max((op['mask_sum_threshold'], 2.0))

    shape = sum_v.shape

    avg = torch.full(sum_v.shape, float('nan'), dtype=torch.complex128, device=device)
    
    non_zero_mask_sum = mask_sum > 0
    avg[non_zero_mask_sum] = (sum_v[non_zero_mask_sum] / mask_sum[non_zero_mask_sum]).to(avg.dtype)
    avg_abs_sq = torch.real(avg * torch.conj(avg)) 

    del non_zero_mask_sum
    gc.collect()
    
    var = torch.full(sum_v.shape, float('nan'), dtype=torch.complex128,device=device)
    thresholded_mask = mask_sum >= op['mask_sum_threshold']
    var[thresholded_mask] = (prod_sum[thresholded_mask] - mask_sum[thresholded_mask] * (avg[thresholded_mask] * torch.conj(avg[thresholded_mask]))) / (mask_sum[thresholded_mask] - 1)
    var = torch.real(var)
    rad = ssnr_get_rad_gpu(shape, device)
    vol_rad = int(torch.floor(torch.min(torch.tensor(shape, device=device)).float() / 2.0).item() + 1)
    ssnr = torch.full((vol_rad,), float('nan'),device=device)

    for r in range(vol_rad):
        shell_mask=abs(rad- r)<=0.5

        final_shell_selection_mask = (
            shell_mask &
            thresholded_mask & 
            torch.isfinite(avg) &
            torch.isfinite(var)
        )
        signal_power_sum = torch.sum(mask_sum[final_shell_selection_mask] * avg_abs_sq[final_shell_selection_mask])
        noise_power_sum = torch.sum(var[final_shell_selection_mask])
   
        if noise_power_sum.item() > 0:
            ssnr[r] = signal_power_sum / noise_power_sum
        else:
            ssnr[r] = 0.0
    assert torch.all(torch.isfinite(ssnr)), "SSNR contains non-finite values after calculation!"
    # print(ssnr)
    fsc = ssnr_to_fsc_gpu(ssnr)
    ssnr= cp.from_dlpack(ssnr)
    return ssnr, fsc
    

def sfscFromSumProd_gpu(results, ret_fsc=False):
    sum_v = results["sum_v"]
    prod_sum_v = results["prod_sum_v"]
    mask_sum = results["mask_sum"]

    sum_v = torch.utils.dlpack.from_dlpack(sum_v.toDlpack())
    prod_sum_v = torch.utils.dlpack.from_dlpack(prod_sum_v.toDlpack())
    mask_sum = torch.utils.dlpack.from_dlpack(mask_sum.toDlpack())

    ssnr, fsc = ssnr_given_stat_gpu_shell_based(sum_v=sum_v, prod_sum=prod_sum_v, mask_sum=mask_sum)

    if ret_fsc:
        return ssnr,fsc
    return ssnr


