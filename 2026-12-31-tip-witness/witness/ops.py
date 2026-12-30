"""Linear measurement operators with exact Fourier-domain inverses (circular boundaries).

Every operator exposes K(x), KT(y), solve(r, S, lam) = (K S K^T + lam I)^{-1} r, where S is a
stationary covariance given by its power spectrum on the image grid, and `period`,
the shift (in pixels) under which K^T A K is invariant.
"""
import numpy as np
from numpy.fft import fft2, ifft2


def freq_radius(shape):
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None]
    return np.sqrt(fy ** 2 + fx ** 2)


def apply_spec(x, H):
    return np.real(ifft2(fft2(x) * H))


class Blur:
    """y = h * x + n. h = delta gives plain denoising."""
    period = 1

    def __init__(self, shape, h=None):
        self.shape = self.mshape = tuple(shape)
        if h is None:
            self.H = np.ones(shape)
        else:
            p = np.zeros(shape); a, b = h.shape
            p[:a, :b] = h / h.sum()
            self.H = fft2(np.roll(p, (-(a // 2), -(b // 2)), (0, 1)))

    def K(self, x): return apply_spec(x, self.H)
    def KT(self, y): return apply_spec(y, np.conj(self.H))
    def solve(self, r, S, lam): return apply_spec(r, 1 / (np.abs(self.H) ** 2 * S + lam))
    def noise(self, rng, sigma): return sigma * rng.standard_normal(self.mshape)


def bicubic_taps(s):
    t = np.abs((np.arange(4 * s) - (4 * s - 1) / 2) / s); a = -0.5
    w = np.where(t <= 1, (a + 2) * t ** 3 - (a + 3) * t ** 2 + 1,
                 np.where(t < 2, a * t ** 3 - 5 * a * t ** 2 + 8 * a * t - 4 * a, 0))
    return w / w.sum()


class Down:
    """y = (h * x) decimated by s + n, with the antialiased bicubic kernel."""

    def __init__(self, shape, s=4):
        self.s = self.period = s; self.shape = tuple(shape)
        self.mshape = (shape[0] // s, shape[1] // s)
        w = bicubic_taps(s); h = np.outer(w, w)
        p = np.zeros(shape); p[:4 * s, :4 * s] = h
        off = -(3 * s // 2)
        self.H = np.conj(fft2(np.roll(p, (off, off), (0, 1))))

    def K(self, x): return apply_spec(x, self.H)[::self.s, ::self.s]

    def KT(self, y):
        u = np.zeros(self.shape); u[::self.s, ::self.s] = y
        return apply_spec(u, np.conj(self.H))

    def _gram(self, S):
        A = np.abs(self.H) ** 2 * S; m, n = self.mshape; s = self.s
        return A.reshape(s, m, s, n).sum((0, 2)) / s ** 2

    def solve(self, r, S, lam): return apply_spec(r, 1 / (self._gram(S * np.ones(self.shape)) + lam))
    def noise(self, rng, sigma): return sigma * rng.standard_normal(self.mshape)


class MRI:
    """Real image, orthonormal 2-D DFT sampled on a point-symmetric mask.

    For a real image and a symmetric mask, keeping the real part of the zero-filled inverse DFT
    is a sufficient statistic; we therefore represent y as the projection P x + P n.
    """
    period = 1

    def __init__(self, shape, mask):
        self.shape = self.mshape = tuple(shape)
        sym = np.roll(mask[::-1, ::-1], (1, 1), (0, 1))
        assert np.array_equal(mask, sym)
        self.H = mask.astype(float)

    def K(self, x): return apply_spec(x, self.H)
    KT = K
    def solve(self, r, S, lam): return apply_spec(r, self.H / (self.H * S + lam))
    def noise(self, rng, sigma): return self.K(sigma * rng.standard_normal(self.mshape))


def radial_line_mask(shape, accel=4, center=0.08, seed=0):
    """Point-symmetric random phase-encode lines with a fully sampled centre."""
    n = shape[0]; rng = np.random.default_rng(seed); k = np.abs(np.fft.fftfreq(n)) * n
    keep = k <= center * n / 2; half = np.arange(1, n // 2)
    p = (1 - half / (n / 2)) ** 1.5; p[keep[half]] = 0
    need = max(0, int(round((n / accel - keep.sum()) / 2)))
    idx = rng.choice(half, need, replace=False, p=p / p.sum()); keep[idx] = True; keep[-idx] = True
    return np.repeat(keep[:, None], shape[1], 1)


def wiener(op, y, S, lam):
    """W y = S K^T (K S K^T + lam I)^{-1} y."""
    return apply_spec(op.KT(op.solve(y, S, lam)), S)


def prox_data(op, z, y, gs2):
    """argmin_x ||Kx-y||^2/(2 s^2) + g/2 ||x-z||^2, gs2 = g s^2."""
    return z + op.KT(op.solve(y - op.K(z), 1.0, gs2))
