"""Lead subsets, random lead removal, additive noise and baseline wander (Sec. IV-E/F)."""
import numpy as np

from .graph import LEADS

SUBSETS = {
    "12": LEADS,
    "limb6": ("I", "II", "III", "aVR", "aVL", "aVF"),
    "prec6": ("V1", "V2", "V3", "V4", "V5", "V6"),
    "I,II,V2": ("I", "II", "V2"),
    "II,V1": ("II", "V1"),
    "I": ("I",),
    "II": ("II",),
}


def subset_mask(M, leads):
    keep = np.array([l in leads for l in LEADS], np.float32)
    out = M * keep
    return out


def random_removal(M, k, seed=0):
    rng = np.random.default_rng(seed)
    out = M.copy()
    for b in range(len(M)):
        avail = np.where(M[b] > 0)[0]
        n_rm = min(k, len(avail) - 1)
        if n_rm > 0:
            out[b, rng.choice(avail, n_rm, replace=False)] = 0
    return out


def add_noise(X, M, snr_db, frac=1 / 3, seed=0):
    """White Gaussian noise at a per-lead SNR on `frac` of the available leads."""
    rng = np.random.default_rng(seed)
    X = X.copy()
    for b in range(len(X)):
        avail = np.where(M[b] > 0)[0]
        n = max(1, int(round(frac * len(avail))))
        for i in rng.choice(avail, n, replace=False):
            p = np.var(X[b, i]) + 1e-12
            X[b, i] += rng.standard_normal(X.shape[-1]) * np.sqrt(p / 10 ** (snr_db / 10))
    return X


def add_baseline_wander(X, M, amp, fs, f=0.4, frac=1 / 3, seed=0):
    rng = np.random.default_rng(seed)
    X = X.copy()
    t = np.arange(X.shape[-1]) / fs
    for b in range(len(X)):
        avail = np.where(M[b] > 0)[0]
        n = max(1, int(round(frac * len(avail))))
        for i in rng.choice(avail, n, replace=False):
            X[b, i] += amp * np.std(X[b, i]) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    return X
