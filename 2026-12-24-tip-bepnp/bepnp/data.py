import glob, os
import numpy as np
from skimage import io, color

ROOT = os.environ.get("BEPNP_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))


def load_set(name):
    files = sorted(glob.glob(os.path.join(ROOT, name, "*.png")))
    out = []
    for f in files:
        im = io.imread(f)
        if im.ndim == 3:
            im = color.rgb2gray(im[..., :3])
        else:
            im = im.astype(float) / 255.0
        out.append((os.path.splitext(os.path.basename(f))[0], im.astype(np.float64)))
    return out


def load_kernels():
    import h5py
    h = h5py.File(os.path.join(ROOT, "kernels", "Levin09.mat"), "r")
    r = h["kernels"]
    ks = [np.array(h[r[i, 0]]).T for i in range(r.shape[0])]
    return [k / k.sum() for k in ks]


def observe(x, k, sigma, seed):
    from .ops import valid_blur
    rng = np.random.default_rng(seed)
    y = valid_blur(x, k)
    return y + sigma * rng.standard_normal(y.shape)
