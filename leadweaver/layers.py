"""Chebyshev graph convolution, prior-biased masked GAT and masked readout."""
import torch
from torch import nn
import torch.nn.functional as F


class ChebConv(nn.Module):
    """Cheb(H) = sum_k T_k(L~) H W_k with L~ = -A_hat_m (Eqs. 6-7)."""

    def __init__(self, d, K=3):
        super().__init__()
        self.K = K
        self.W = nn.ModuleList([nn.Linear(d, d, bias=(k == 0)) for k in range(K)])

    def forward(self, H, A_hat):
        L = -A_hat
        T0 = H
        out = self.W[0](T0)
        if self.K > 1:
            T1 = L @ H
            out = out + self.W[1](T1)
            for k in range(2, self.K):
                T2 = 2 * (L @ T1) - T0
                out = out + self.W[k](T2)
                T0, T1 = T1, T2
        return out


class GCNConv(nn.Module):
    """First-order GCN propagation A_hat H W (ablation)."""

    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, d)

    def forward(self, H, A_hat):
        return A_hat @ self.lin(H)


class MaskedGAT(nn.Module):
    """Multi-head GAT whose logits are biased by log(A_hat + eps) (Eqs. 8-10)."""

    def __init__(self, d, heads=4, eps=1e-3):
        super().__init__()
        assert d % heads == 0
        self.h, self.dh, self.eps = heads, d // heads, eps
        self.W = nn.Linear(d, d, bias=False)
        self.a_src = nn.Parameter(torch.randn(heads, self.dh) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(heads, self.dh) * 0.1)
        self.last_attention = None

    def forward(self, H, A_hat, m):
        B, N, _ = H.shape
        Wh = self.W(H).view(B, N, self.h, self.dh)
        s_dst = (Wh * self.a_dst).sum(-1)            # (B, N, h)
        s_src = (Wh * self.a_src).sum(-1)
        e = F.leaky_relu(s_dst[:, :, None, :] + s_src[:, None, :, :], 0.2)  # (B, i, j, h)
        e = e + torch.log(A_hat + self.eps)[..., None]
        mf = m.float()
        c = (mf[:, :, None] * mf[:, None, :]) + torch.eye(N, device=H.device)[None]
        e = e.masked_fill((c == 0)[..., None], float("-inf"))
        alpha = torch.softmax(e, dim=2)
        self.last_attention = alpha.detach().mean(-1)
        out = torch.einsum("bijh,bjhd->bihd", alpha, Wh)
        return out.reshape(B, N, -1)


class MaskedReadout(nn.Module):
    """Gated attention pooling over available leads + mean pooling (Sec. III-F)."""

    def __init__(self, d, h=32):
        super().__init__()
        self.V = nn.Linear(d, h)
        self.w = nn.Linear(h, 1, bias=False)
        self.last_weights = None

    def forward(self, H, m):
        s = self.w(torch.tanh(self.V(H))).squeeze(-1)
        s = s.masked_fill(m == 0, float("-inf"))
        pi = torch.softmax(s, dim=1)
        self.last_weights = pi.detach()
        att = (pi[..., None] * H).sum(1)
        mf = m.float()
        mean = (mf[..., None] * H).sum(1) / mf.sum(1, keepdim=True).clamp_min(1)
        return torch.cat([att, mean], dim=-1)
