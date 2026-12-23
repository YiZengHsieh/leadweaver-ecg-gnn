"""Tune the single regularisation weight of each linear/variational baseline
on held-out validation images (scikit-image camera, astronaut, coffee; not in
any test set), kernel Levin #1, sigma in {2.55, 7.65}/255.  Writes
results/tuned_params.json."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from skimage import data, color, transform
from bepnp.data import load_kernels, observe
from bepnp.ops import crop_c
from bepnp import baselines as B
from bepnp.proposed import psnr

val = [transform.resize(color.rgb2gray(data.astronaut()), (256, 256)),
       transform.resize(data.camera() / 255.0, (256, 256)),
       transform.resize(color.rgb2gray(data.coffee()), (256, 320))]
k = load_kernels()[0]
grid = np.geomspace(0.01, 1e5, 22)
cands = {
    "wiener": lambda y, s, c: B.wiener(y, k, s, "reflect", nsr=c * s * s),
    "tikh": lambda y, s, c: B.tikhonov_grad(y, k, s, "reflect", lam=c * s * s),
    "tikh_masked": lambda y, s, c: B.tikhonov_grad_masked(y, k, s, lam=c * s * s),
    "tv": lambda y, s, c: B.tv_admm(y, k, s, masked=True, lam=c * s * s),
    "hyperlap": lambda y, s, c: B.hyper_laplacian(y, k, s, lam=c / (s * s)),
}
res = {}
for name, f in cands.items():
    sc = []
    for c in grid:
        v = []
        for si, s in enumerate([2.55 / 255, 7.65 / 255]):
            for j, x in enumerate(val):
                y = observe(x, k, s, 1000 + j + 10 * si)
                v.append(psnr(f(y, s, c), crop_c(x, k)))
        sc.append(np.mean(v))
    best = float(grid[int(np.argmax(sc))])
    res[name] = {"c": best, "grid": grid.tolist(), "psnr": sc}
    print(name, best, max(sc), flush=True)
os.makedirs("results", exist_ok=True)
json.dump(res, open("results/tuned_params.json", "w"), indent=1)
