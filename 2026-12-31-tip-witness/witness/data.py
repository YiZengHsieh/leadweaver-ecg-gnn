"""Data loading and task definitions."""
import os, glob
import numpy as np, h5py
from skimage import io, color
from .ops import Blur, Down, MRI, radial_line_mask, freq_radius

DD = os.environ.get('WITNESS_DATA', 'data')


def crop(im, h, w):
    a, b = (im.shape[0] - h) // 2, (im.shape[1] - w) // 2; return im[a:a + h, b:b + w]


def load(name):
    """List of (id, image in [0,1]). BSD-cal = images 25-68, used only to set the prior spectrum and calibrate."""
    if name == 'Brain':
        v = io.imread(f'{DD}/brain/brain.tiff').astype(float); v = v if v.shape[0] < 20 else v.transpose(2, 0, 1)
        return [(f'slice{i}', v[i][:v[i].shape[0] // 16 * 16, :v[i].shape[1] // 16 * 16] / v.max()) for i in range(len(v))]
    d = 'BSD68' if name.startswith('BSD') else name; fs = sorted(glob.glob(f'{DD}/{d}/*.png'))
    if name == 'BSD24': fs = fs[:24]
    if name == 'BSD-cal': fs = fs[24:]
    out = []
    for f in fs:
        im = io.imread(f).astype(float) / 255; im = im if im.ndim == 2 else color.rgb2gray(im[..., :3])
        if name in ('Set12', 'BSD-cal'): im = crop(im, 256, 256)
        elif name == 'Kodak24': im = crop(im, 384, 384)
        else: im = im[:im.shape[0] // 16 * 16, :im.shape[1] // 16 * 16]
        out.append((os.path.basename(f)[:-4], im))
    return out


def prior_spectrum(shape, c, p, f0): return c / (freq_radius(shape) ** 2 + f0 ** 2) ** (p / 2)


def fit_prior():
    """Isotropic power law fitted (log-log least squares) to the BSD-cal periodograms."""
    P = 0
    for _, x in load('BSD-cal'):
        w = np.outer(np.hanning(256), np.hanning(256)); z = (x - x.mean()) * w
        P = P + np.abs(np.fft.fft2(z)) ** 2 / (w ** 2).sum()
    P /= 44; r = freq_radius((256, 256)); m = (r > .02) & (r < .5)
    b, a = np.polyfit(np.log(r[m]), np.log(P[m]), 1); return float(np.exp(a)), float(-b), 0.01


def kernel(i):
    with h5py.File(f'{DD}/weights/Levin09.mat') as f: return np.array(f[f['kernels'][:].ravel()[i]]).T


def task(name, shape):
    """-> operator, noise std (image range [0,1])."""
    if name == 'sr': return Down(shape, 4), 2.55 / 255
    if name == 'deblur': return Blur(shape, kernel(0)), 7.65 / 255
    if name == 'denoise': return Blur(shape), 25 / 255
    if name == 'mri': return MRI(shape, radial_line_mask(shape, 4)), 5 / 255
