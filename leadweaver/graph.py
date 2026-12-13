"""Lead-graph construction and masked normalisation (Sec. III-B, Eqs. 1-4)."""
import numpy as np
import torch
from torch import nn

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
N_LEADS = len(LEADS)
LIMB_ANGLES = {"I": 0, "II": 60, "III": 120, "aVR": -150, "aVL": -30, "aVF": 90}
TERRITORIES = (("I", "aVL", "V5", "V6"), ("II", "III", "aVF"), ("aVR", "V1"))


def _axis_distance(a, b):
    """Wrapped angle between two lead axes, in [0, 90] degrees (sign-agnostic)."""
    d = abs(a - b) % 360
    d = min(d, 360 - d)
    return min(d, 180 - d)


def physiological_prior(row_normalise=True):
    """Hexaxial cos^2 limb edges, precordial neighbours and anatomical territories."""
    idx = {l: i for i, l in enumerate(LEADS)}
    P = np.zeros((N_LEADS, N_LEADS))
    for a, ta in LIMB_ANGLES.items():
        for b, tb in LIMB_ANGLES.items():
            if a != b:
                d = _axis_distance(ta, tb)
                if d <= 60:
                    P[idx[a], idx[b]] = np.cos(np.deg2rad(d)) ** 2
    prec = [f"V{i}" for i in range(1, 7)]
    for k in range(6):
        for step, w in ((1, 1.0), (2, 0.5)):
            if k + step < 6:
                i, j = idx[prec[k]], idx[prec[k + step]]
                P[i, j] = P[j, i] = max(P[i, j], w)
    for terr in TERRITORIES:
        for a in terr:
            for b in terr:
                if a != b:
                    P[idx[a], idx[b]] = max(P[idx[a], idx[b]], 0.5)
    if row_normalise:
        P = P / np.maximum(P.sum(1, keepdims=True), 1e-12)
    return P.astype(np.float32)


class LearnedAdjacency(nn.Module):
    """Low-rank adaptive adjacency Lrn = rowsoftmax(sym ReLU(E1 E2^T)), zero diagonal (Eq. 2)."""

    def __init__(self, n=N_LEADS, e=8):
        super().__init__()
        self.E1 = nn.Parameter(torch.randn(n, e) * 0.3)
        self.E2 = nn.Parameter(torch.randn(n, e) * 0.3)

    def forward(self):
        S = 0.5 * (torch.relu(self.E1 @ self.E2.T) + torch.relu(self.E2 @ self.E1.T))
        eye = torch.eye(S.shape[0], dtype=torch.bool, device=S.device)
        S = S.masked_fill(eye, float("-inf"))
        return torch.softmax(S, dim=1)


class Adjacency(nn.Module):
    """Working adjacency A. kind in {hybrid, phys, learned, uniform, identity}."""

    def __init__(self, kind="hybrid", e=8):
        super().__init__()
        self.kind = kind
        self.register_buffer("prior", torch.tensor(physiological_prior()))
        if kind in ("hybrid", "learned"):
            self.learned = LearnedAdjacency(e=e)
        if kind == "hybrid":
            self.b = nn.Parameter(torch.zeros(()))

    @property
    def beta(self):
        return torch.sigmoid(self.b) if self.kind == "hybrid" else None

    def forward(self):
        n = self.prior.shape[0]
        if self.kind == "phys":
            A = self.prior
        elif self.kind == "learned":
            A = self.learned()
        elif self.kind == "hybrid":
            A = self.beta * self.prior + (1 - self.beta) * self.learned()
        elif self.kind == "uniform":
            A = (torch.ones(n, n, device=self.prior.device) - torch.eye(n, device=self.prior.device)) / (n - 1)
        elif self.kind == "identity":
            A = torch.zeros(n, n, device=self.prior.device)
        else:
            raise ValueError(self.kind)
        return 0.5 * (A + A.T)


def masked_normalised(A, m):
    """A_hat_m = D~^-1/2 (Dm A Dm + Dm) D~^-1/2 for a batch of masks (Eq. 4).

    A: (N, N); m: (B, N) in {0,1}. Returns (B, N, N); rows/cols of absent leads are 0.
    """
    m = m.float()
    Am = m[:, :, None] * A[None] * m[:, None, :] + torch.diag_embed(m)
    deg = Am.sum(-1)
    dinv = torch.where(deg > 0, deg.clamp_min(1e-12).rsqrt(), torch.zeros_like(deg))
    return dinv[:, :, None] * Am * dinv[:, None, :]
