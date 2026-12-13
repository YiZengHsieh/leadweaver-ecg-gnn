"""Smoke tests on random tensors (no downloads): python -m pytest -q tests"""
import numpy as np
import torch

from leadweaver.graph import LEADS, masked_normalised, physiological_prior
from leadweaver.models import MODELS, build_model
from leadweaver.robustness import SUBSETS, random_removal, subset_mask
from leadweaver.train import lead_drop, metrics, predict, train_model


def _batch(B=16, T=128, n_rr=3):
    g = torch.Generator().manual_seed(0)
    return (torch.randn(B, 12, T, generator=g), torch.ones(B, 12), torch.randn(B, n_rr, generator=g))


def test_prior_is_row_stochastic():
    A = physiological_prior()
    A = torch.as_tensor(A) if not torch.is_tensor(A) else A
    assert A.shape == (12, 12)
    assert torch.allclose(A.sum(1).float(), torch.ones(12), atol=1e-5)


def test_masked_operator_ignores_missing_leads():
    A = torch.as_tensor(physiological_prior()).float()
    m = torch.ones(2, 12)
    m[0, 3:] = 0
    Ah = masked_normalised(A, m)
    assert torch.all(Ah[0, :, 3:] == 0) and torch.all(Ah[0, 3:, :] == 0)


def test_all_models_forward():
    x, m, r = _batch()
    for name in MODELS:
        out = build_model(name)(x, m, r)
        assert out.shape == (16,), name


def test_missing_leads_and_record_mode():
    x, m, r = _batch()
    model = build_model("leadweaver").eval()
    m2 = torch.as_tensor(subset_mask(m.numpy(), SUBSETS["II"]))
    assert torch.isfinite(model(x, m2, r)).all()
    rec = build_model("leadweaver", n_rr=0, record=True)
    assert rec(torch.randn(2, 12, 1000), torch.ones(2, 12), torch.zeros(2, 0)).shape == (2,)


def test_lead_drop_keeps_one():
    m = torch.ones(64, 12)
    d = lead_drop(m, 0.99)
    assert (d.sum(1) >= 1).all()
    assert (random_removal(np.ones((5, 12), np.float32), 11).sum(1) >= 1).all()


def test_short_training_runs():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((96, 12, 128)).astype(np.float32)
    y = (rng.random(96) < 0.4).astype(np.float32)
    X[y == 1, :, 60:70] += 2.0                               # make the task learnable
    train = (X, np.ones((96, 12), np.float32), np.zeros((96, 3), np.float32), y)
    model = build_model("leadweaver")
    train_model(model, train, epochs=3, bs=32, log=lambda *a: None)
    p = predict(model, *train[:3])
    assert set(metrics(y, p)) >= {"AUROC", "F1", "BAcc"}
    assert len(LEADS) == 12
