"""Ablations, kernel sweep, convergence traces and spectral analysis
(Set12 images 01-07, 256x256)."""
import sys, os, json, time, zlib, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bepnp.data import load_set, load_kernels, observe
from bepnp.ops import crop_c, psf2otf, embed_c, circ_conv, circ_corr, valid_blur
from bepnp.proposed import bepnp, masked_prox, psnr
from bepnp.baselines import METHODS

KS = load_kernels()
IMGS = [t for t in load_set("Set12") if t[1].shape == (256, 256)]
VARIANTS = {
    "default": {},
    "init=replicate": {"init": "replicate"}, "init=zero": {"init": "zero"},
    "no-precond": {"precond": False},
    "T=4": {"T": 4}, "T=12": {"T": 12}, "T=16": {"T": 16},
    "lam=0.1": {"lam": 0.1}, "lam=0.5": {"lam": 0.5}, "lam=1.0": {"lam": 1.0},
    "den=bm3d_full": {"denoiser": "bm3d_full"}, "den=nlm": {"denoiser": "nlm"}, "den=tv": {"denoiser": "tv"},
    "cg=3": {"cg_iters": 3}, "cg=10": {"cg_iters": 10},
    "sigma1=25": {"sigma1": 25 / 255}, "sigma1=75": {"sigma1": 75 / 255},
}
SWEEP = ["PnP-BM3D-harmonic", "PnP-BM3D-reflect", "TV-masked", "Tikh-masked", "HyperLap-taper"]


def obs(name, x, ki, sig):
    k = KS[ki]; s = sig / 255
    return k, s, observe(x, k, s, zlib.crc32(f"Set12{name}{ki}{sig}".encode()))


def job(a):
    kind = a[0]
    if kind == "var":
        _, v, name, x = a
        k, s, y = obs(name, x, 0, 2.55)
        t = time.time(); e = bepnp(y, k, s, **VARIANTS[v]); dt = time.time() - t
        return dict(kind=kind, variant=v, img=name, psnr=psnr(crop_c(e, k), crop_c(x, k)), time=dt)
    if kind == "sweep":
        _, m, ki, name, x = a
        k, s, y = obs(name, x, ki, 2.55)
        t = time.time()
        e = crop_c(bepnp(y, k, s), k) if m == "BE-PnP (ours)" else METHODS[m](y, k, s)
        return dict(kind=kind, method=m, k=ki, img=name, psnr=psnr(e, crop_c(x, k)), time=time.time() - t)


def traces():
    out = {}
    name, x = IMGS[4]
    k, s, y = obs(name, x, 0, 2.55)
    _, tr = bepnp(y, k, s, x_true_ext=x, return_trace=True, T=16)
    out["psnr_iter"] = tr["psnr"]; out["cg_iters"] = tr["cg_iters"]
    shp = x.shape; K = psf2otf(k, shp); M = embed_c(np.ones_like(y), k); ye = embed_c(y, k)
    for g in [1e-3, 1e-2, 1e-1]:
        for pc in [True, False]:
            log = []
            masked_prox(ye, M, K, ye, g, ye.copy(), iters=100, tol=1e-12, precond=pc, log=log)
            out[f"cg_g{g}_pc{int(pc)}"] = log
    return out


def spectrum():
    """Eigenvalues of P^{-1}(K^T M K + g I) on a 48x48 crop (dense)."""
    from skimage import data, transform
    res = {}
    for ki in [0, 3]:
        k = KS[ki]; n = 48 + k.shape[0] - 1
        K = psf2otf(k, (n, n)); M = np.zeros((n, n)); h = k.shape[0] // 2; M[h:n - h, h:n - h] = 1
        g = 1e-2
        cols = []
        for i in range(n * n):
            e = np.zeros(n * n); e[i] = 1; e = e.reshape(n, n)
            Ae = circ_corr(M * circ_conv(e, K), K) + g * e
            cols.append(np.real(np.fft.ifft2(np.fft.fft2(Ae) / (np.abs(K) ** 2 + g))).ravel())
        A = np.array(cols).T
        ev = np.sort(np.real(np.linalg.eigvals(A)))
        res[f"k{ki}"] = dict(ev=ev.tolist(), band=int((M == 0).sum()), n=n * n,
                             nonunit=int(np.sum(np.abs(ev - 1) > 1e-6)))
    return res


def boundary_mismatch():
    """Energy of y - crop(circ(x_c)) model error and its location."""
    out = []
    for ds in ["Set12", "Kodak24", "BSD68"]:
        for name, x in load_set(ds):
            for ki in [0, 3]:
                k = KS[ki]; y = valid_blur(x, k); xc = crop_c(x, k)
                r = y - circ_conv(xc, psf2otf(k, xc.shape))
                h = k.shape[0]
                band = np.zeros(r.shape, bool); band[:h] = band[-h:] = True; band[:, :h] = band[:, -h:] = True
                out.append(dict(ds=ds, img=name, k=ki, rmse=float(np.sqrt(np.mean(r ** 2))),
                                frac_band=float(np.sum(r[band] ** 2) / np.sum(r ** 2)),
                                band_area=float(band.mean())))
    return out


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    json.dump(boundary_mismatch(), open("results/mismatch.json", "w"))
    json.dump(spectrum(), open("results/spectrum.json", "w"))
    json.dump(traces(), open("results/traces.json", "w"))
    jobs = [("var", v, n, x) for v in VARIANTS for n, x in IMGS]
    jobs += [("sweep", m, ki, n, x) for m in SWEEP + ["BE-PnP (ours)"] for ki in range(8) for n, x in IMGS]
    out = []
    with Pool(int(os.environ.get("NPROC", 1))) as p:
        for i, r in enumerate(p.imap_unordered(job, jobs)):
            out.append(r); json.dump(out, open("results/ablation.json", "w"))
            if i % 20 == 0:
                print(i, len(jobs), flush=True)
