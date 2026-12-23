import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bepnp.ops import psf2otf, circ_conv, circ_corr, crop_c, embed_c, valid_blur, harmonic_extend
from bepnp.proposed import masked_prox, bepnp, psnr

rng = np.random.default_rng(0)


def _kernel(h=9):
    k = rng.random((h, h)); return k / k.sum()


def test_valid_equals_masked_circular():
    k = _kernel(); x = rng.random((40, 50))
    assert np.abs(crop_c(circ_conv(x, psf2otf(k, x.shape)), k) - valid_blur(x, k)).max() < 1e-12


def test_crop_embed_adjoint():
    k = _kernel(7); a = rng.random((30, 30)); b = rng.random((24, 24))
    assert abs(np.sum(crop_c(a, k) * b) - np.sum(a * embed_c(b, k))) < 1e-10


def test_circ_corr_is_adjoint():
    k = _kernel(5); K = psf2otf(k, (20, 20)); a = rng.random((20, 20)); b = rng.random((20, 20))
    assert abs(np.sum(circ_conv(a, K) * b) - np.sum(a * circ_corr(b, K))) < 1e-10


def test_pcg_matches_dense():
    k = _kernel(5); n = 16; K = psf2otf(k, (n, n))
    y = rng.random((n - 4, n - 4)); ye = embed_c(y, k); M = embed_c(np.ones_like(y), k)
    z = rng.random((n, n)); g = 0.05
    x, _ = masked_prox(ye, M, K, z, g, np.zeros((n, n)), iters=500, tol=1e-12)
    A = np.zeros((n * n, n * n))
    for i in range(n * n):
        e = np.zeros(n * n); e[i] = 1; e = e.reshape(n, n)
        A[:, i] = (circ_corr(M * circ_conv(e, K), K) + g * e).ravel()
    b = (circ_corr(M * ye, K) + g * z).ravel()
    assert np.abs(np.linalg.solve(A, b) - x.ravel()).max() < 1e-6


def test_harmonic_keeps_data():
    k = _kernel(7); y = rng.random((20, 20)); u = harmonic_extend(y, k)
    assert np.allclose(crop_c(u, k), y)


def test_bepnp_improves_on_observation():
    from skimage import data, transform
    x = transform.resize(data.camera() / 255.0, (96, 96)); k = _kernel(7)
    y = valid_blur(x, k) + 0.01 * rng.standard_normal((90, 90))
    e = crop_c(bepnp(y, k, 0.01, denoiser="tv", T=4), k)
    assert psnr(e, crop_c(x, k)) > psnr(y, crop_c(x, k)) + 1.0
