"""Numerical illustration of Proposition 3: error injected by the circular
proximal step from the boundary mismatch alone (noise-free, z = x_c), as a
function of gamma, for kernels k1 and k4 on all Set12 images. Also the same
for the exact masked step. Writes results/ringing.json."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bepnp.data import load_set, load_kernels
from bepnp.ops import psf2otf, crop_c, embed_c, valid_blur, circ_conv
from bepnp.proposed import masked_prox
KS = load_kernels(); gammas = np.geomspace(1e-4, 1, 9).tolist()
out = {"gammas": gammas}
for ki in [0, 3]:
    k = KS[ki]; circ, exact = [], []
    for name, x in load_set("Set12"):
        y = valid_blur(x, k); xc = crop_c(x, k); Kc = psf2otf(k, xc.shape)
        Ke = psf2otf(k, x.shape); M = embed_c(np.ones_like(y), k); ye = embed_c(y, k)
        z = np.zeros_like(xc)  # zero prior target isolates the data term's mismatch response
        rc, re = [], []
        for g in gammas:
            # circular step with z = x_c: error is purely due to the mismatch r
            X = (np.conj(Kc) * np.fft.fft2(y) + g * np.fft.fft2(xc)) / (np.abs(Kc) ** 2 + g)
            e = np.real(np.fft.ifft2(X)) - xc
            rc.append(float(np.sqrt(np.mean(e ** 2))) * 255)
            xe, _ = masked_prox(ye, M, Ke, x, g, x.copy(), iters=50, tol=1e-10)
            re.append(float(np.sqrt(np.mean((crop_c(xe, k) - xc) ** 2))) * 255)
        circ.append(rc); exact.append(re)
    out[f"k{ki}"] = {"circ": np.mean(circ, 0).tolist(), "exact": np.mean(exact, 0).tolist()}
json.dump(out, open("results/ringing.json", "w")); print(out)
