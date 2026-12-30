import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, pytest
from witness import ops, audit

SH = (64, 64)
def make(name):
    if name == 'blur': return ops.Blur(SH, np.outer([1, 2, 3, 1], [2, 1, 1.]))
    if name == 'id': return ops.Blur(SH)
    if name == 'down': return ops.Down(SH, 4)
    return ops.MRI(SH, ops.radial_line_mask(SH, 4))
S = 1e-3 / (ops.freq_radius(SH) ** 2 + 1e-4)
ALL = ['blur', 'id', 'down', 'mri']

@pytest.mark.parametrize('n', ALL)
def test_adjoint_and_inverse(n):
    op = make(n); r = np.random.default_rng(0); x = r.standard_normal(SH); y = op.K(r.standard_normal(SH))
    assert abs((op.K(x) * y).sum() - (x * op.KT(y)).sum()) < 1e-9
    z = op.solve(y, S, .01); assert np.allclose(op.K(ops.apply_spec(op.KT(z), S)) + .01 * z, y, atol=1e-9)

def test_bands_sum_to_identity():
    B = audit.band_specs(SH, 1); assert np.allclose(sum(audit.band_specs(SH, 4)), sum(B)); assert np.all(sum(B) <= 1 + 1e-12)

@pytest.mark.parametrize('n', ALL)
def test_window_variance_matches_brute_force(n):
    op = make(n); A = audit.Auditor(op, S, .1); r = np.random.default_rng(1); xh = r.standard_normal(SH); C = A.claims(xh); b = 5
    for j, D in enumerate(A.D):
        full = np.zeros((16, 256)); full[b] = C[j]['v'][b]; eta = A.WT(ops.apply_spec(audit.unblocks(full, SH, 16), D))
        assert np.isclose(np.sqrt((eta ** 2).sum()), C[j]['sd'][b], rtol=1e-6)
        g = ops.apply_spec(audit.unblocks(full, SH, 16), D) / C[j]['n1'][b] - op.KT(eta) / C[j]['n2'][b]
        assert np.isclose(np.sqrt((g * ops.apply_spec(g, S)).sum()), C[j]['g'][b], rtol=1e-5)
        y = op.K(r.standard_normal(SH)); assert np.isclose((eta * y).sum(), A.stat(C, y)[j][b])

def test_thinning_independence_and_exact_null():
    op = make('down'); A = audit.Auditor(op, S, .1 * np.sqrt(5)); r = np.random.default_rng(2); x = r.standard_normal(SH); z = []
    for _ in range(60):
        y1, y2, s1, s2 = audit.thin(op.K(x) + op.noise(r, .1), op, .1, .5, r); xh = ops.wiener(op, y1, S, s1 ** 2)
        C = A.claims(xh); T = A.stat(C, y2); th, _ = A.truth(C, x)
        z += [(T[j] - th[j] * C[j]['n2']) / (s2 * C[j]['sd']) for j in range(2)]
    z = np.concatenate(z); assert abs(z.mean()) < .06 and abs(z.std() - 1) < .05

def test_half_rule():
    r = np.random.default_rng(3); d, dh = r.standard_normal((2, 100, 256)); a = (d * dh).sum(1) / (dh ** 2).sum(1)
    assert np.array_equal(((d - dh) ** 2).sum(1) < (d ** 2).sum(1), a > .5)

def test_ebh_never_exceeds_and_bh_order():
    p = np.r_[np.full(5, 1e-6), np.linspace(.2, 1, 95)]; assert audit.bh(p, .1).sum() == 5 and audit.by(p, .1).sum() == 5
    assert audit.ebh(np.r_[np.full(5, 10.), np.zeros(95)], .1).sum() == 5
