"""Fairness check: extra padding width for padded PnP-BM3D solvers
(Set12 256x256 images, kernel k4, sigma 2.55). Writes results/padwidth.json."""
import sys, os, json, zlib
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bepnp.data import load_set, load_kernels, observe
from bepnp.ops import crop_c
from bepnp.baselines import pnp_hqs
from bepnp.proposed import psnr
KS = load_kernels(); IMGS = [t for t in load_set("Set12") if t[1].shape == (256, 256)]


def job(a):
    mode, extra, name, x = a
    k = KS[3]; s = 2.55 / 255
    y = observe(x, k, s, zlib.crc32(f"Set12{name}3{2.55}".encode()))
    e = pnp_hqs(y, k, s, mode, extra=extra)
    return dict(mode=mode, extra=extra, img=name, psnr=psnr(e, crop_c(x, k)))


if __name__ == "__main__":
    jobs = [(m, e, n, x) for m in ["reflect", "harmonic"] for e in [0, 16, 32, 64] for n, x in IMGS]
    with Pool(4) as p:
        out = p.map(job, jobs)
    json.dump(out, open("results/padwidth.json", "w"))
