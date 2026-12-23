"""Linear operators for boundary-exact deconvolution.

Conventions: x is the latent image on the extended domain (H, W);
y = crop(circconv(x, k)) has size (H-h+1, W-w+1) and equals the 'valid'
linear convolution of x with k (Proposition 1 in the paper).
"""
import numpy as np
from scipy.signal import convolve2d
from scipy.sparse.linalg import cg, LinearOperator  # noqa: F401  (kept for users)


def psf2otf(k, shape):
    """Optical transfer function of kernel k centred at the origin."""
    h, w = k.shape
    pad = np.zeros(shape)
    pad[:h, :w] = k
    pad = np.roll(pad, (-(h // 2), -(w // 2)), axis=(0, 1))
    return np.fft.fft2(pad)


def circ_conv(x, K):
    return np.real(np.fft.ifft2(np.fft.fft2(x) * K))


def circ_corr(x, K):
    return np.real(np.fft.ifft2(np.fft.fft2(x) * np.conj(K)))


def valid_blur(x, k):
    """Physically realistic observation: linear convolution, valid part only."""
    return convolve2d(x, k, mode="valid")


def crop_c(x, k):
    h, w = k.shape
    return x[h // 2: x.shape[0] - h // 2, w // 2: x.shape[1] - w // 2]


def embed_c(y, k):
    """Adjoint of crop_c (zero filling of the band)."""
    h, w = k.shape
    out = np.zeros((y.shape[0] + h - 1, y.shape[1] + w - 1))
    out[h // 2: h // 2 + y.shape[0], w // 2: w // 2 + y.shape[1]] = y
    return out


def mask_c(y, k):
    return embed_c(np.ones_like(y), k)


def pad_reflect(y, k):
    h, w = k.shape
    return np.pad(y, ((h // 2, h // 2), (w // 2, w // 2)), mode="symmetric")


def pad_replicate(y, k):
    h, w = k.shape
    return np.pad(y, ((h // 2, h // 2), (w // 2, w // 2)), mode="edge")


def harmonic_extend(y, k, extra=0, iters=None):
    """Extend y to the extended domain (plus `extra` pixels) by solving the
    Laplace equation in the unknown band with Dirichlet data y (interior) and
    periodic wrap-around (Liu & Jia-style smooth boundary).  Solved exactly in
    the Fourier domain via a masked CG on the periodic Laplacian."""
    h, w = k.shape
    ph, pw = h // 2 + extra, w // 2 + extra
    H, W = y.shape[0] + 2 * ph, y.shape[1] + 2 * pw
    known = np.zeros((H, W), bool)
    known[ph:ph + y.shape[0], pw:pw + y.shape[1]] = True
    x0 = np.pad(y, ((ph, ph), (pw, pw)), mode="edge")
    # periodic Laplacian eigenvalues
    u = np.fft.fftfreq(H)[:, None]
    v = np.fft.fftfreq(W)[None, :]
    L = (2 - 2 * np.cos(2 * np.pi * u)) + (2 - 2 * np.cos(2 * np.pi * v))
    unk = ~known
    n = unk.sum()

    def lap(z):
        return np.real(np.fft.ifft2(np.fft.fft2(z) * L))

    def A(vv):
        z = np.zeros((H, W)); z[unk] = vv
        return lap(z)[unk]

    b = -lap(np.where(known, x0, 0.0))[unk]
    xu = x0[unk].copy()
    r = b - A(xu); p = r.copy(); rs = r @ r
    for _ in range(iters or 400):
        Ap = A(p); a = rs / (p @ Ap + 1e-30)
        xu += a * p; r -= a * Ap; rn = r @ r
        if np.sqrt(rn) < 1e-6 * np.sqrt(n):
            break
        p = r + (rn / rs) * p; rs = rn
    out = x0.copy(); out[unk] = xu
    return out


def edgetaper(y, k, K=None):
    """MATLAB-style edgetaper: blend y with its circularly blurred version
    using linear ramps of the kernel's length at the four borders."""
    H, W = y.shape
    if K is None:
        K = psf2otf(k, y.shape)
    blurred = circ_conv(y, K)

    def ramp(n, L):
        wgt = np.ones(n)
        wgt[:L] = np.linspace(0, 1, L + 1)[1:]
        wgt[-L:] = wgt[:L][::-1]
        return wgt
    alpha = np.outer(ramp(H, k.shape[0]), ramp(W, k.shape[1]))
    return alpha * y + (1 - alpha) * blurred
