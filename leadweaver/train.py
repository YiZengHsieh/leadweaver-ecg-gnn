"""Training objective (Eq. 11), lead dropout, noise augmentation and evaluation."""
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def lead_drop(m, rho_max=0.75, gen=None):
    """Drop each available lead with a per-sample rate rho ~ U(0, rho_max); keep >= 1 lead."""
    B, N = m.shape
    rho = torch.rand(B, 1, generator=gen) * rho_max
    keep = (torch.rand(B, N, generator=gen) >= rho).float() * m
    empty = keep.sum(1) == 0
    if empty.any():
        for b in torch.where(empty)[0]:
            avail = torch.where(m[b] > 0)[0]
            keep[b, avail[torch.randint(len(avail), (1,), generator=gen)]] = 1
    return keep


def noise_aug(x, m, frac=1 / 3, gen=None):
    """Corrupt a random third of the available leads with Gaussian noise of random amplitude."""
    B, N, T = x.shape
    sel = (torch.rand(B, N, generator=gen) < frac).float() * m
    amp = torch.rand(B, N, 1, generator=gen) * 1.0
    return x + sel[..., None] * amp * torch.randn(x.shape, generator=gen)


def wbce(logit, y, w_pos):
    return F.binary_cross_entropy_with_logits(logit, y, pos_weight=torch.tensor(w_pos))


def train_model(model, train, epochs=3, bs=128, lr=3e-3, lam_c=0.5, lead_dropout=True,
                consistency=True, noise=True, frac=1.0, seed=0, log=print):
    """Train with Eq. (11). train = (X, m, r, y) numpy arrays."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    X, M, R, Y = (torch.tensor(a) for a in train)
    n = len(X)
    if frac < 1:
        idx = torch.randperm(n, generator=gen)[: int(frac * n)]
        X, M, R, Y = X[idx], M[idx], R[idx], Y[idx]
        n = len(X)
    ybar = float(Y.mean())
    w_pos = (1 - ybar) / max(ybar, 1e-6)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(n / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(steps, 1))
    hist = []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        tot = 0.0
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            x, m, r, y = X[b], M[b], R[b], Y[b]
            if noise:
                x = noise_aug(x, m, gen=gen)
            loss = wbce(model(x, m, r), y, w_pos)
            if lead_dropout:
                mt = lead_drop(m, gen=gen)
                lt = model(x, mt, r)
                loss = loss + wbce(lt, y, w_pos)
                if consistency and lam_c > 0:
                    with torch.no_grad():
                        p_full = torch.sigmoid(model(x, m, r))
                    loss = loss + lam_c * F.binary_cross_entropy_with_logits(lt, p_full)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        hist.append(tot / n)
        log(f"    epoch {ep + 1}/{epochs} loss {hist[-1]:.4f} ({time.time() - t0:.0f}s)")
    return hist, time.time() - t0


@torch.no_grad()
def predict(model, X, M, R, bs=512):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(torch.sigmoid(model(torch.as_tensor(X[i:i + bs]), torch.as_tensor(M[i:i + bs]),
                                       torch.as_tensor(R[i:i + bs]))))
    return torch.cat(out).numpy()


def metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    se = float(((yh == 1) & (y == 1)).sum() / max((y == 1).sum(), 1))
    sp = float(((yh == 0) & (y == 0)).sum() / max((y == 0).sum(), 1))
    return {"AUROC": float(roc_auc_score(y, p)), "AP": float(average_precision_score(y, p)),
            "F1": float(f1_score(y, yh)), "Se": se, "Sp": sp, "BAcc": (se + sp) / 2}
