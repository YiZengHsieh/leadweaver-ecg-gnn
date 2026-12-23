"""Main benchmark: 20 baselines + BE-PnP on Set12, Kodak24 (gray), BSD68.
Usage: python scripts/run_benchmark.py CONFIG_NAME  (see CONFIGS)"""
import sys, os, json, time, zlib, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from skimage.metrics import structural_similarity as ssim
from bepnp.data import load_set, load_kernels, observe
from bepnp.ops import crop_c
from bepnp.baselines import METHODS
from bepnp.proposed import bepnp, psnr

CONFIGS = {
    "main": [("Set12", 0, 2.55), ("Set12", 3, 2.55), ("Kodak24", 0, 2.55),
             ("BSD68", 3, 2.55, 24)],
    "noise": [("Set12", 0, 7.65), ("Set12", 3, 7.65)],
}
SAVE = {("Set12", "05"), ("Set12", "01"), ("Kodak24", "kodim23"), ("Kodak24", "kodim08"),
        ("BSD68", "test003"), ("BSD68", "test027")}
KS = load_kernels()


def band_psnr(e, x, w=16):
    m = np.zeros(x.shape, bool); m[:w] = m[-w:] = True; m[:, :w] = m[:, -w:] = True
    mse_b = np.mean((e[m] - x[m]) ** 2); mse_i = np.mean((e[~m] - x[~m]) ** 2)
    return 10 * np.log10(1 / mse_b), 10 * np.log10(1 / mse_i)


def run_case(args):
    ds, name, x, ki, sig = args
    k = KS[ki]; s = sig / 255
    seed = zlib.crc32(f"{ds}{name}{ki}{sig}".encode())
    y = observe(x, k, s, seed); xc = crop_c(x, k)
    rows = []; ests = {}
    meths = list(METHODS.items()) + [("BE-PnP (ours)", lambda y, k, s: crop_c(bepnp(y, k, s), k))]
    for m, f in meths:
        t = time.time(); e = f(y, k, s); dt = time.time() - t
        bp, ip = band_psnr(e, xc)
        rows.append(dict(ds=ds, img=name, k=ki, sigma=sig, method=m, psnr=psnr(e, xc),
                         ssim=float(ssim(e, xc, data_range=1.0)), band=bp, interior=ip, time=dt))
        if (ds, name) in SAVE:
            ests[m] = e.astype(np.float32)
    if ests:
        os.makedirs("results/est", exist_ok=True)
        np.savez_compressed(f"results/est/{ds}_{name}_k{ki}_s{sig}.npz", x=xc.astype(np.float32),
                            y=y.astype(np.float32), **ests)
    return rows


if __name__ == "__main__":
    cfg = sys.argv[1]
    jobs = []
    out = []
    if os.path.exists(f"results/bench_{cfg}.json"):  # resume: keep finished cases
        out = json.load(open(f"results/bench_{cfg}.json"))
    done = {(r["ds"], r["img"], r["k"], r["sigma"]) for r in out}
    for c in CONFIGS[cfg]:
        ds, ki, sig = c[:3]
        imgs = load_set(ds)[: (c[3] if len(c) > 3 else None)]  # optional subset size
        for name, x in imgs:
            if (ds, name, ki, sig) not in done:
                jobs.append((ds, name, x, ki, sig))
    jobs.sort(key=lambda j: -j[2].size)
    os.makedirs("results", exist_ok=True)
    with Pool(int(os.environ.get("NPROC", 4))) as p:
        for i, r in enumerate(p.imap_unordered(run_case, jobs)):
            out += r
            json.dump(out, open(f"results/bench_{cfg}.json", "w"))
            print(i + 1, len(jobs), r[0]["ds"], r[0]["img"], r[-1]["psnr"], flush=True)
