"""Planted hallucinations: in 10% of the claims the detail is replaced by foreign detail of equal energy.
Only planted claims whose true coefficient is at most 1/2 are scored (filter overlap can let neighbouring true detail in).
usage: run_planted.py TASK DATASET REST"""
import sys, os, json, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..')); warnings.filterwarnings('ignore')
import numpy as np
from witness import data, ops, audit, evaluate as E
from witness.ops import apply_spec
task, ds, rest = sys.argv[1:4]; pr = data.fit_prior(); rows = []; AU = {}
ims = data.load(ds); don = [x for _, x in data.load('BSD-cal')[20:44]]
for ii, (n, x) in enumerate(ims):
    z = np.load(f'out/xhat/{task}_{ds}_{n}.npz'); xh, y2 = z[rest].astype(float), z['y2'].astype(float); op, s = data.task(task, x.shape)
    S = data.prior_spectrum(x.shape, *pr); s2 = s * np.sqrt(5)
    A = AU.setdefault(x.shape, audit.Auditor(op, S, s2)); rng = np.random.default_rng(ii)
    f = np.tile(don[ii % 24], (2, 2))[:x.shape[0], :x.shape[1]]; xp = xh.copy(); masks = []
    for D in A.D:
        v = audit.blocks(apply_spec(xh, D), 16); u = audit.blocks(apply_spec(f, D), 16)
        rms = np.sqrt((v ** 2).mean(1)); ok = np.nonzero(rms >= 4 / 255)[0]; m = np.zeros(len(v), bool)
        m[rng.choice(ok, max(1, len(ok) // 10), replace=False)] = len(ok) > 0
        u = u * (rms / np.maximum(np.sqrt((u ** 2).mean(1)), 1e-9))[:, None]
        xp += audit.unblocks((u - v) * m[:, None], x.shape, 16); masks.append(m)
    C = A.claims(xp); T = np.concatenate(A.stat(C, y2)); th, a = map(np.concatenate, A.truth(C, x)); pl = np.concatenate(masks)
    cat = lambda k: np.concatenate([c[k] for c in C]); band = np.repeat([0, 1, 2], len(masks[0]))
    for kap in (0., .5, 1.):
        lab, el, zc = audit.decide(T, cat('n2'), cat('sd'), cat('g'), cat('rms'), cat('vis'), s2, kappa=kap)
        for b in range(3):
            q = pl & (band == b) & np.isfinite(lab) & (a <= .5); q0 = pl & (band == b) & np.isfinite(lab); g = ~pl & (band == b) & np.isfinite(lab) & (a > .5)
            rows.append(dict(task=task, img=ii, band=b, kappa=kap, n=int(q.sum()), nall=int(q0.sum()), cert=int((lab[q] == 1).sum()), ref=int((lab[q] == -1).sum()),
                             ng=int(g.sum()), gcert=int((lab[g] == 1).sum()), gref=int((lab[g] == -1).sum()), a_pl=float(np.nansum(a[q])), th_med=float(np.median(th[q])) if q.any() else 0.))
    if ii == 0: np.savez_compressed(f'out/planted_{task}.npz', xp=xp, xh=xh, x=x, lab=lab, mask=pl)
json.dump(rows, open(f'out/planted_{task}_{ds}.json', 'w'))
