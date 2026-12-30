"""Ablations on saved restorations: window size, orientation, contrast, tau; plus the Wiener-posterior baseline.
usage: run_ablation.py TASK DATASET"""
import sys, os, json, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..')); warnings.filterwarnings('ignore')
import numpy as np
from witness import data, ops, audit, evaluate as E
task, ds = sys.argv[1:3]; pr = data.fit_prior(); ims = data.load(ds)[:12]; shape = ims[0][1].shape
op, s = data.task(task, shape); S = data.prior_spectrum(shape, *pr); s2 = s * np.sqrt(5); out = []; gp = []
cat = lambda C, k: np.concatenate([c[k] for c in C])
V = {'default': {}, 'w8': dict(w=8), 'w32': dict(w=32), 'orient2': dict(orient=2), 'orient4': dict(orient=4), 'matched': dict(matched=True)}
AU = {k: audit.Auditor(op, S, s2, **v) for k, v in V.items()}
AF = audit.Auditor(op, S, s)
for ii, (n, x) in enumerate(ims):
    z = np.load(f'out/xhat/{task}_{ds}_{n}.npz')
    for r in [k for k in z.files if k not in ('x', 'y', 'y1', 'y2')]:
        xh = z[r].astype(float)
        for k, A in AU.items():
            C = A.claims(xh); T = np.concatenate(A.stat(C, z['y2'].astype(float))); th, a = map(np.concatenate, A.truth(C, x))
            for tau in ((.25, .5, .75) if k == 'default' else (.5,)):
                for kap in (0., 1.):
                    l = audit.decide(T, *[cat(C, q) for q in ('n2', 'sd', 'g', 'rms', 'vis')], s2, tau=tau, kappa=kap)[0]
                    cov = float(np.sum(cat(C, 'n1')[l == 1]) / np.sum(cat(C, 'n1')))
                    out.append(dict(task=task, var=k, tau=tau, kappa=kap, img=ii, rest=r, cov=cov, **{q: float(v) for q, v in E.rates(l, th, a, tau).items()}))
        C = AF.claims(xh); m = np.concatenate(AF.stat(C, z['y'].astype(float))) / np.maximum(cat(C, 'n1'), 1e-12)
        var = np.concatenate([np.einsum('bi,bi->b', c['v'] @ (G[0] - G[1]), c['v']) for c, G in zip(C, AF.G)]) / np.maximum(cat(C, 'n1'), 1e-12) ** 2
        gp.append(np.stack([m, np.sqrt(np.maximum(var, 1e-20))]))
json.dump(out, open(f'out/abl_{task}_{ds}.json', 'w')); np.save(f'out/gp_{task}_{ds}.npy', np.concatenate(gp, 1).astype('f4')); print('done')
