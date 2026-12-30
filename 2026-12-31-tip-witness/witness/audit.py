"""The WITNESS audit: thinning, band/window claims, withheld-evidence statistics, FDR control."""
import numpy as np
from scipy.stats import norm
from .ops import apply_spec, freq_radius, wiener

CUTS = (0.0625, 0.125, 0.25)          # cycles/pixel, band edges


def thin(y, op, sigma, alpha, rng):
    """y1 = y + alpha w, y2 = y - w/alpha: independent given x for Gaussian noise."""
    w = op.noise(rng, sigma)
    return y + alpha * w, y - w / alpha, sigma * np.sqrt(1 + alpha ** 2), sigma * np.sqrt(1 + alpha ** -2)


def band_specs(shape, orient=1):
    """Smooth radial (and optional angular) partition; the bands plus a low-pass sum to one."""
    r = np.maximum(freq_radius(shape), 1e-9)
    def low(c): return np.cos(np.pi / 2 * np.clip(np.log2(r / c) + 0.5, 0, 1)) ** 2
    L = [low(c) for c in CUTS]
    rad = [L[1] - L[0], L[2] - L[1], 1 - L[2]]      # coarse, middle, fine
    if orient == 1: return rad
    fy = np.fft.fftfreq(shape[0])[:, None]; fx = np.fft.fftfreq(shape[1])[None]
    th = np.arctan2(fy, fx); out = []
    A = [np.abs(np.cos(th - np.pi * k / orient)) ** (2 * orient - 2) for k in range(orient)]
    tot = sum(A)
    return [R * a / tot for R in rad for a in A]


def blocks(im, w):
    a, b = im.shape
    return im.reshape(a // w, w, b // w, w).transpose(0, 2, 1, 3).reshape(-1, w * w)


def unblocks(v, shape, w):
    a, b = shape
    return v.reshape(a // w, b // w, w, w).transpose(0, 2, 1, 3).reshape(a, b)


def window_matrix(apply_fn, shape, w, period):
    """Restriction to one w-by-w window of a self-adjoint operator invariant to `period` shifts."""
    base = (shape[0] // 2 // w * w, shape[1] // 2 // w * w); M = np.zeros((w * w, w * w))
    for a in range(period):
        for b in range(period):
            e = np.zeros(shape); e[base[0] + a, base[1] + b] = 1
            r = apply_fn(e)
            for i in range(a, w, period):
                for j in range(b, w, period):
                    di, dj = i - a, j - b
                    rows = (base[0] - di + np.arange(w)) % shape[0]
                    cols = (base[1] - dj + np.arange(w)) % shape[1]
                    M[i * w + j] = r[np.ix_(rows, cols)].ravel()
    return (M + M.T) / 2


class Auditor:
    """Pre-computes window covariances for one operator, noise level and window size."""

    def __init__(self, op, S, sigma2, w=16, orient=1, matched=False):
        self.op, self.S, self.s2, self.w = op, S, sigma2, w
        self.lam = sigma2 ** 2; self.D = band_specs(op.shape, orient)
        S0 = np.ones(op.shape)
        if matched: self.W = op.KT; self.WT = op.K
        else:
            self.W = lambda y: wiener(op, y, S, self.lam)
            self.WT = lambda x: op.solve(op.K(apply_spec(x, S)), S, self.lam)
        self.H = lambda x: self.W(op.K(x))
        HT = lambda x: op.KT(self.WT(x))
        self.Q, self.G = [], []
        for D in self.D:
            d = lambda x, D=D: apply_spec(x, D)
            f = lambda g: window_matrix(g, op.shape, w, op.period)
            self.Q.append(f(lambda e: d(self.W(self.WT(d(e))))))
            self.G.append((f(lambda e: d(apply_spec(d(e), S))),
                           f(lambda e: .5 * (d(self.H(apply_spec(d(e), S))) + d(apply_spec(HT(d(e)), S)))),
                           f(lambda e: d(self.H(apply_spec(HT(d(e)), S))))))

    def claims(self, xhat):
        """Everything that depends on the restoration only: v, n1, n2, noise scale, bias scale."""
        Hx = self.H(xhat); out = []
        for j, D in enumerate(self.D):
            v = blocks(apply_spec(xhat, D), self.w); h = blocks(apply_spec(Hx, D), self.w)
            n1 = (v * v).sum(1); n2 = (v * h).sum(1)
            q = lambda M: np.einsum('bi,bi->b', v @ M, v)
            sd = np.sqrt(np.maximum(q(self.Q[j]), 1e-30))          # per unit noise
            A, B, C = self.G[j]
            n1s, n2s = np.maximum(n1, 1e-12), np.where(np.abs(n2) < 1e-12, 1e-12, n2)
            g = np.sqrt(np.maximum(q(A) / n1s ** 2 - 2 * q(B) / (n1s * n2s) + q(C) / n2s ** 2, 0))
            out.append(dict(v=v, n1=n1, n2=n2, sd=sd, g=g, rms=np.sqrt(n1 / self.w ** 2), vis=n2 / n1s))
        return out

    def stat(self, claims, y):
        """T_b = <v_b, D W y>."""
        R = self.W(y)
        return [(c['v'] * blocks(apply_spec(R, D), self.w)).sum(1) for c, D in zip(claims, self.D)]

    def truth(self, claims, x):
        """Oracle quantities, for evaluation only: theta (measurement level), a (image level)."""
        Hx = self.H(x); th, a = [], []
        for c, D in zip(claims, self.D):
            th.append((c['v'] * blocks(apply_spec(Hx, D), self.w)).sum(1) / np.where(c['n2'] == 0, 1e-12, c['n2']))
            a.append((c['v'] * blocks(apply_spec(x, D), self.w)).sum(1) / np.maximum(c['n1'], 1e-12))
        return th, a


# ---- multiple testing -------------------------------------------------------------------------
def bh(p, q):
    m = len(p)
    if m == 0: return np.zeros(0, bool)
    o = np.argsort(p); k = np.nonzero(p[o] <= q * np.arange(1, m + 1) / m)[0]
    r = np.zeros(m, bool)
    if len(k): r[o[:k[-1] + 1]] = True
    return r


def by(p, q): return bh(p, q / np.sum(1 / np.arange(1, len(p) + 1))) if len(p) else np.zeros(0, bool)


def ebh(loge, q):
    m = len(loge)
    if m == 0: return np.zeros(0, bool)
    o = np.argsort(-loge); k = np.nonzero(loge[o] >= np.log(m / (q * np.arange(1, m + 1))))[0]
    r = np.zeros(m, bool)
    if len(k): r[o[:k[-1] + 1]] = True
    return r


def decide(T, n2, sd, g, rms, vis, sigma2, tau=0.5, kappa=0.0, q=0.1, snr0=1.0, rmin=1 / 255, rule='bh'):
    """Labels per claim: 1 certified, -1 refuted, 0 undecided, nan = no claim (negligible detail)."""
    s = sigma2 * sd; claim = rms >= rmin
    margin = (1 - tau - kappa * g) * n2 / s                      # planned signal-to-noise ratio
    elig = claim & (n2 > 0) & (margin >= snr0)
    lab = np.where(claim, 0.0, np.nan)
    zc = (T - (tau + kappa * g) * n2) / s; zr = ((tau - kappa * g) * n2 - T) / s
    marginr = (tau - kappa * g) * n2 / s
    eligr = claim & (n2 > 0) & (marginr >= snr0)
    f = {'bh': lambda z, m: bh(norm.sf(z), q), 'by': lambda z, m: by(norm.sf(z), q),
         'none': lambda z, m: norm.sf(z) <= q, 'bonf': lambda z, m: norm.sf(z) <= q / max(len(z), 1),
         'ebh': lambda z, m: ebh(m * z - m ** 2 / 2, q)}[rule]
    # e-value tilt: planned margin, capped at the level where a rejection already becomes possible
    cap = np.sqrt(2 * np.log(max(elig.sum(), 2) / q)); capr = np.sqrt(2 * np.log(max(eligr.sum(), 2) / q))
    c = np.zeros(len(T), bool); r = np.zeros(len(T), bool)
    c[elig] = f(zc[elig], np.minimum(margin[elig], cap)); r[eligr] = f(zr[eligr], np.minimum(marginr[eligr], capr))
    lab[r & ~c] = -1; lab[c & ~r] = 1
    return lab, elig, zc


def gate(xhat, claims, labels, aud, theta=None):
    """Remove refuted detail: x~ = xhat - sum_j D_j-band content of refuted windows."""
    out = xhat.copy()
    for c, l in zip(claims, labels):
        out -= unblocks(c['v'] * (l == -1)[:, None], xhat.shape, aud.w)
    return out
