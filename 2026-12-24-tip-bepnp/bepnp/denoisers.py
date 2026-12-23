"""Plug-in denoisers (images in [0,1], sigma in [0,1] units)."""
import numpy as np
import bm3d
from skimage.restoration import denoise_nl_means, denoise_tv_chambolle


def bm3d_ht(x, sigma):
    """BM3D, hard-thresholding stage only (used inside every PnP loop)."""
    return bm3d.bm3d(x, sigma_psd=max(sigma, 1e-3),
                     stage_arg=bm3d.BM3DStages.HARD_THRESHOLDING)


def bm3d_full(x, sigma):
    return bm3d.bm3d(x, sigma_psd=max(sigma, 1e-3))


def nlm(x, sigma):
    s = max(sigma, 1e-3)
    return denoise_nl_means(x, h=0.8 * s, sigma=s, patch_size=5,
                            patch_distance=6, fast_mode=True)


def tv(x, sigma):
    return denoise_tv_chambolle(x, weight=max(sigma, 1e-3) * 0.9)


DENOISERS = {"bm3d": bm3d_ht, "bm3d_full": bm3d_full, "nlm": nlm, "tv": tv}
