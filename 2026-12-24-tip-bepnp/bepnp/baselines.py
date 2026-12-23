"""Re-implemented comparison methods (20).  Every function maps (y, k, sigma)
to an estimate with the shape of y (central region)."""
import numpy as np
from skimage.restoration import richardson_lucy, unsupervised_wiener
from .ops import (psf2otf, circ_conv, circ_corr, embed_c, crop_c, edgetaper,
                  pad_reflect, harmonic_extend)
from .proposed import masked_prox
from .denoisers import DENOISERS


def _grad_otf(shape):
    dx = np.zeros(shape); dx[0, 0] = -1; dx[0, -1] = 1
    dy = np.zeros(shape); dy[0, 0] = -1; dy[-1, 0] = 1
    return np.fft.fft2(dx), np.fft.fft2(dy)


def _pad(y, k, mode, extra):
    h, w = k.shape
    ph, pw = h // 2 + extra, w // 2 + extra
    if mode == "reflect":
        yp = np.pad(y, ((ph, ph), (pw, pw)), mode="symmetric")
    elif mode == "harmonic":
        yp = harmonic_extend(y, k, extra=extra)
    elif mode == "edgetaper":
        return edgetaper(y, k), (0, 0)
    else:
        return y.copy(), (0, 0)
    return yp, (ph, pw)


def _unpad(x, off, shape):
    return x[off[0]:off[0] + shape[0], off[1]:off[1] + shape[1]]


# ---------------------------------------------------------------- linear
def wiener(y, k, s, mode="circ", nsr=None, extra=0):
    yp, off = _pad(y, k, mode, extra)
    K = psf2otf(k, yp.shape)
    nsr = nsr if nsr is not None else max(s, 1e-3) ** 2 / 0.02
    X = np.conj(K) * np.fft.fft2(yp) / (np.abs(K) ** 2 + nsr)
    return np.clip(_unpad(np.real(np.fft.ifft2(X)), off, y.shape), 0, 1)


def tikhonov_grad(y, k, s, mode="circ", lam=None, extra=0):
    yp, off = _pad(y, k, mode, extra)
    K = psf2otf(k, yp.shape); Dx, Dy = _grad_otf(yp.shape)
    lam = lam if lam is not None else 8.0 * max(s, 1e-3) ** 2 / 0.01 * 0.01
    X = np.conj(K) * np.fft.fft2(yp) / (np.abs(K) ** 2 + lam * (np.abs(Dx) ** 2 + np.abs(Dy) ** 2))
    return np.clip(_unpad(np.real(np.fft.ifft2(X)), off, y.shape), 0, 1)


def tikhonov_grad_masked(y, k, s, lam=None, iters=200):
    """Boundary-exact Tikhonov (Reeves 2005 / masked CG)."""
    lam = lam if lam is not None else 8.0 * max(s, 1e-3) ** 2
    shp = (y.shape[0] + k.shape[0] - 1, y.shape[1] + k.shape[1] - 1)
    K = psf2otf(k, shp); Dx, Dy = _grad_otf(shp)
    M = embed_c(np.ones_like(y), k); ye = embed_c(y, k)
    G = np.abs(Dx) ** 2 + np.abs(Dy) ** 2

    def A(v):
        return circ_corr(M * circ_conv(v, K), K) + lam * np.real(np.fft.ifft2(np.fft.fft2(v) * G))
    b = circ_corr(M * ye, K)
    P = np.abs(K) ** 2 + lam * G + 1e-8
    x = harmonic_extend(y, k); r = b - A(x)
    zr = np.real(np.fft.ifft2(np.fft.fft2(r) / P)); p = zr.copy(); rz = np.vdot(r, zr)
    for _ in range(iters):
        Ap = A(p); a = rz / np.vdot(p, Ap); x += a * p; r -= a * Ap
        if np.linalg.norm(r) < 1e-6 * np.linalg.norm(b):
            break
        zr = np.real(np.fft.ifft2(np.fft.fft2(r) / P)); rn = np.vdot(r, zr)
        p = zr + rn / rz * p; rz = rn
    return np.clip(crop_c(x, k), 0, 1)


def unsup_wiener(y, k, s, extra=0):
    yp = np.pad(y, ((k.shape[0] // 2,) * 2, (k.shape[1] // 2,) * 2), mode="symmetric")
    x, _ = unsupervised_wiener(yp, k, clip=False, rng=0)
    return np.clip(x[k.shape[0] // 2:k.shape[0] // 2 + y.shape[0],
                     k.shape[1] // 2:k.shape[1] // 2 + y.shape[1]], 0, 1)


# ---------------------------------------------------------------- RL
def rl_zero(y, k, s, iters=30):
    return np.clip(richardson_lucy(np.clip(y, 1e-4, 1), k, num_iter=iters, clip=False), 0, 1)


def rl_masked(y, k, s, iters=30):
    """Bertero & Boccacci (2005) boundary-aware RL on the extended domain."""
    shp = (y.shape[0] + k.shape[0] - 1, y.shape[1] + k.shape[1] - 1)
    K = psf2otf(k, shp); M = embed_c(np.ones_like(y), k); ye = embed_c(np.clip(y, 1e-4, 1), k)
    norm = np.maximum(circ_corr(M, K), 1e-3)
    x = harmonic_extend(np.clip(y, 1e-4, 1), k)
    x = np.maximum(x, 1e-4)
    for _ in range(iters):
        ratio = M * ye / np.maximum(circ_conv(x, K), 1e-6)
        x = x * circ_corr(ratio, K) / norm
    return np.clip(crop_c(x, k), 0, 1)


# ---------------------------------------------------------------- TV / sparse priors
def _shrink(v, t):
    return np.sign(v) * np.maximum(np.abs(v) - t, 0)


def tv_admm(y, k, s, mode="circ", lam=None, rho=None, iters=60, extra=0, masked=False):
    """Anisotropic TV deconvolution by ADMM.  masked=True gives the
    Almeida & Figueiredo (2013) boundary-exact version."""
    lam = lam if lam is not None else 0.6 * max(s, 1e-3) ** 2 / 0.01 * 0.01 + 2e-4
    rho = rho if rho is not None else 10 * lam
    if masked:
        shp = (y.shape[0] + k.shape[0] - 1, y.shape[1] + k.shape[1] - 1)
        M = embed_c(np.ones_like(y), k); ye = embed_c(y, k); off = None
        x = harmonic_extend(y, k)
    else:
        yp, off = _pad(y, k, mode, extra); shp = yp.shape; x = yp.copy()
    K = psf2otf(k, shp); Dx, Dy = _grad_otf(shp)
    den = rho * (np.abs(Dx) ** 2 + np.abs(Dy) ** 2)
    wx = np.zeros(shp); wy = np.zeros(shp); ux = np.zeros(shp); uy = np.zeros(shp)
    if masked:
        v = circ_conv(x, K); uv = np.zeros(shp); mu = rho
    for _ in range(iters):
        if masked:
            rhs = mu * np.conj(K) * np.fft.fft2(v + uv)
            Den = mu * np.abs(K) ** 2 + den
        else:
            rhs = np.conj(K) * np.fft.fft2(yp); Den = np.abs(K) ** 2 + den
        rhs = rhs + rho * (np.conj(Dx) * np.fft.fft2(wx - ux) + np.conj(Dy) * np.fft.fft2(wy - uy))
        x = np.real(np.fft.ifft2(rhs / (Den + 1e-10)))
        gx = circ_conv(x, Dx); gy = circ_conv(x, Dy)
        wx = _shrink(gx + ux, lam / rho); wy = _shrink(gy + uy, lam / rho)
        ux += gx - wx; uy += gy - wy
        if masked:
            kx = circ_conv(x, K)
            v = (M * ye + mu * (kx - uv)) / (M + mu)
            uv += v - kx
    est = crop_c(x, k) if masked else _unpad(x, off, y.shape)
    return np.clip(est, 0, 1)


def hyper_laplacian(y, k, s, alpha=2 / 3, lam=None, iters=6):
    """Krishnan & Fergus (2009) half-quadratic with |.|^alpha, edgetaper boundary."""
    yp = edgetaper(y, k)
    lam = lam if lam is not None else 2e3 / max(s * 255, 0.5)
    K = psf2otf(k, yp.shape); Dx, Dy = _grad_otf(yp.shape)
    KtY = np.conj(K) * np.fft.fft2(yp)
    x = yp.copy(); beta = 1.0
    for _ in range(iters):
        gx = circ_conv(x, Dx); gy = circ_conv(x, Dy)
        wx = _lp_shrink(gx, beta, alpha); wy = _lp_shrink(gy, beta, alpha)
        num = lam * KtY + beta * (np.conj(Dx) * np.fft.fft2(wx) + np.conj(Dy) * np.fft.fft2(wy))
        x = np.real(np.fft.ifft2(num / (lam * np.abs(K) ** 2 + beta * (np.abs(Dx) ** 2 + np.abs(Dy) ** 2))))
        beta *= 2 * np.sqrt(2)
    return np.clip(x, 0, 1)


def _lp_shrink(v, beta, alpha, n=8):
    """argmin_w |w|^alpha + beta/2 (w-v)^2 by Newton on w>0 branch."""
    a = np.abs(v); w = a.copy()
    for _ in range(n):
        g = alpha * np.maximum(w, 1e-8) ** (alpha - 1) + beta * (w - a)
        hh = alpha * (alpha - 1) * np.maximum(w, 1e-8) ** (alpha - 2) + beta
        w = np.maximum(w - g / np.where(np.abs(hh) < 1e-8, 1e-8, hh), 0)
    keep = (np.abs(w) ** alpha + beta / 2 * (w - a) ** 2) < beta / 2 * a ** 2
    return np.sign(v) * np.where(keep, w, 0)


def wiener_bm3d(y, k, s):
    """Two-stage: regularized Wiener (reflect pad) followed by BM3D with an
    effective noise level estimated from the Wiener noise gain."""
    nsr = max(s, 1e-3) ** 2 / 0.005
    yp, off = _pad(y, k, "reflect", 0)
    K = psf2otf(k, yp.shape)
    G = np.conj(K) / (np.abs(K) ** 2 + nsr)
    x = np.real(np.fft.ifft2(G * np.fft.fft2(yp)))
    s_eff = s * np.sqrt(np.mean(np.abs(G) ** 2))
    x = DENOISERS["bm3d"](np.clip(x, 0, 1), max(s_eff, 1e-3))
    return np.clip(_unpad(x, off, y.shape), 0, 1)


# ---------------------------------------------------------------- PnP-HQS
def pnp_hqs(y, k, s, mode="circ", denoiser="bm3d", T=8, sigma1=49 / 255,
            lam=0.23, extra=0, masked=False):
    """DPIR-style PnP-HQS (Zhang et al. 2022) with a classical denoiser;
    boundary handled by `mode` (circ / reflect / edgetaper / harmonic) or
    masked=True (boundary exact, CG proximal without preconditioner)."""
    den = DENOISERS[denoiser]
    sigmas = np.geomspace(sigma1, max(s, 1e-3), T)
    if masked:
        shp = (y.shape[0] + k.shape[0] - 1, y.shape[1] + k.shape[1] - 1)
        K = psf2otf(k, shp); M = embed_c(np.ones_like(y), k); ye = embed_c(y, k)
        z = harmonic_extend(y, k); x = z.copy()
        for t in range(T):
            g = lam * s ** 2 / sigmas[t] ** 2
            x, _ = masked_prox(ye, M, K, z, g, x, iters=30, precond=True)
            z = den(np.clip(x, -0.2, 1.2), sigmas[t])
        return np.clip(crop_c(z, k), 0, 1)
    yp, off = _pad(y, k, mode, extra)
    K = psf2otf(k, yp.shape); FY = np.conj(K) * np.fft.fft2(yp)
    z = yp.copy()
    for t in range(T):
        g = lam * s ** 2 / sigmas[t] ** 2
        x = np.real(np.fft.ifft2((FY + g * np.fft.fft2(z)) / (np.abs(K) ** 2 + g)))
        z = den(np.clip(x, -0.2, 1.2), sigmas[t])
    return np.clip(_unpad(z, off, y.shape), 0, 1)


import json as _json, os as _os
_P = {"wiener": 100.0, "tikh": 215.4, "tikh_masked": 100.0, "tv": 4.64, "hyperlap": 0.215}
_pf = _os.path.join(_os.path.dirname(__file__), "..", "results", "tuned_params.json")
if _os.path.exists(_pf):
    _P.update({kk: vv["c"] for kk, vv in _json.load(open(_pf)).items()})


def _w(mode):
    return lambda y, k, s: wiener(y, k, s, mode, nsr=_P["wiener"] * s * s)


def _t(mode):
    return lambda y, k, s: tikhonov_grad(y, k, s, mode, lam=_P["tikh"] * s * s)


def _tv(mode=None, masked=False):
    return lambda y, k, s: tv_admm(y, k, s, mode or "circ", lam=_P["tv"] * s * s, masked=masked)


METHODS = {
    "Wiener-circ": _w("circ"),
    "Wiener-taper": _w("edgetaper"),
    "Wiener-reflect": _w("reflect"),
    "Tikh-circ": _t("circ"),
    "Tikh-reflect": _t("reflect"),
    "Tikh-harmonic": _t("harmonic"),
    "Tikh-masked": lambda y, k, s: tikhonov_grad_masked(y, k, s, lam=_P["tikh_masked"] * s * s),
    "UnsupWiener": unsup_wiener,
    "RL-zero": rl_zero,
    "RL-masked": rl_masked,
    "TV-circ": _tv("circ"),
    "TV-reflect": _tv("reflect"),
    "TV-masked": _tv(masked=True),
    "HyperLap-taper": lambda y, k, s: hyper_laplacian(y, k, s, lam=_P["hyperlap"] / (s * s)),
    "Wiener+BM3D": wiener_bm3d,
    "PnP-BM3D-circ": lambda y, k, s: pnp_hqs(y, k, s, "circ"),
    "PnP-BM3D-reflect": lambda y, k, s: pnp_hqs(y, k, s, "reflect"),
    "PnP-BM3D-harmonic": lambda y, k, s: pnp_hqs(y, k, s, "harmonic"),
    "PnP-NLM-masked": lambda y, k, s: pnp_hqs(y, k, s, denoiser="nlm", masked=True),
    "PnP-TV-masked": lambda y, k, s: pnp_hqs(y, k, s, denoiser="tv", masked=True),
}
