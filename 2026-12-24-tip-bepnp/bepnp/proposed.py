"""BE-PnP: boundary-exact plug-and-play HQS deconvolution.

Model  y = M (k * x) + n  with x on the extended domain (Prop. 1).
Iterate for t = 1..T (sigma_t geometric from sigma_1 to sigma_n):
   gamma_t = lam * sigma_n^2 / sigma_t^2
   x_t = argmin ||y - M K x||^2 + gamma_t ||x - z_{t-1}||^2   (PCG, circulant
         preconditioner P = K^T K + gamma_t I, warm start)          [masked_prox]
   z_t = D(x_t, sigma_t)                                           [denoiser]
"""
import numpy as np
from .ops import psf2otf, circ_conv, circ_corr, embed_c, crop_c, harmonic_extend, pad_replicate
from .denoisers import DENOISERS


def masked_prox(y_emb, Mmask, K, z, gamma, x0, iters=30, tol=1e-6,
                precond=True, log=None):
    """Solve (K^T M K + gamma I) x = K^T M y + gamma z by (P)CG.
    y_emb: y embedded on the extended domain; Mmask: 0/1 mask."""
    absK2 = np.abs(K) ** 2

    def A(v):
        return circ_corr(Mmask * circ_conv(v, K), K) + gamma * v

    def Pinv(r):
        if not precond:
            return r
        return np.real(np.fft.ifft2(np.fft.fft2(r) / (absK2 + gamma)))

    b = circ_corr(Mmask * y_emb, K) + gamma * z
    x = x0.copy()
    r = b - A(x)
    zr = Pinv(r); p = zr.copy(); rz = np.vdot(r, zr)
    nb = np.linalg.norm(b) + 1e-30
    it = 0
    for it in range(1, iters + 1):
        Ap = A(p)
        a = rz / (np.vdot(p, Ap) + 1e-30)
        x += a * p
        r -= a * Ap
        rel = np.linalg.norm(r) / nb
        if log is not None:
            log.append(rel)
        if rel < tol:
            break
        zr = Pinv(r)
        rz_new = np.vdot(r, zr)
        p = zr + (rz_new / rz) * p
        rz = rz_new
    return x, it


def bepnp(y, k, sigma_n, denoiser="bm3d", T=8, sigma1=49 / 255, lam=0.23,
          init="harmonic", cg_iters=30, precond=True, x_true_ext=None,
          return_trace=False):
    """Returns the estimate on the extended domain (H+h-1, W+w-1)."""
    den = DENOISERS[denoiser]
    Hx, Wx = y.shape[0] + k.shape[0] - 1, y.shape[1] + k.shape[1] - 1
    K = psf2otf(k, (Hx, Wx))
    y_emb = embed_c(y, k)
    Mmask = embed_c(np.ones_like(y), k)
    if init == "harmonic":
        z = harmonic_extend(y, k)
    elif init == "replicate":
        z = pad_replicate(y, k)
    else:  # zero
        z = y_emb.copy()
    x = z.copy()
    sigmas = np.geomspace(sigma1, max(sigma_n, 1e-3), T)
    trace = {"psnr": [], "cg_iters": []}
    for t in range(T):
        gamma = lam * sigma_n ** 2 / sigmas[t] ** 2
        x, nit = masked_prox(y_emb, Mmask, K, z, gamma, x, iters=cg_iters,
                             precond=precond)
        z = den(np.clip(x, -0.2, 1.2), sigmas[t])
        trace["cg_iters"].append(nit)
        if x_true_ext is not None:
            trace["psnr"].append(psnr(crop_c(z, k), crop_c(x_true_ext, k)))
    out = np.clip(z, 0, 1)
    return (out, trace) if return_trace else out


def psnr(a, b):
    mse = np.mean((np.clip(a, 0, 1) - b) ** 2)
    return 10 * np.log10(1.0 / max(mse, 1e-12))
