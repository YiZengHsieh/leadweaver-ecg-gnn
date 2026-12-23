"""Times the linear-algebra part of BE-PnP (8 masked PCG solves, J=30) and one
BM3D-HT call on a Kodak-size problem.  Writes results/timing.json."""
import sys, os, time, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bepnp.data import load_set, load_kernels, observe
from bepnp.ops import psf2otf, embed_c, harmonic_extend
from bepnp.proposed import masked_prox
from bepnp.denoisers import bm3d_ht
x = load_set("Kodak24")[0][1]; k = load_kernels()[0]; s = 2.55 / 255
y = observe(x, k, s, 0); K = psf2otf(k, x.shape); M = embed_c(np.ones_like(y), k); ye = embed_c(y, k)
t = time.time(); z = harmonic_extend(y, k); th = time.time() - t
t = time.time(); xx = z.copy()
for g in 0.23 * s ** 2 / np.geomspace(49 / 255, s, 8) ** 2:
    xx, _ = masked_prox(ye, M, K, z, g, xx, iters=30, tol=0)
tl = time.time() - t
t = time.time(); bm3d_ht(np.clip(xx, 0, 1), 0.05); tb = time.time() - t
r = dict(harmonic=th, pcg_total=tl, bm3d_ht_call=tb, shape=list(x.shape))
json.dump(r, open("results/timing.json", "w")); print(r)
