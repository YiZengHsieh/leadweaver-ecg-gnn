"""PSNR of gated images from saved restorations. usage: run_gate.py TASK DATASET"""
import sys, os, json, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..')); warnings.filterwarnings('ignore')
import numpy as np
from witness import data, audit
task, ds = sys.argv[1:3]; pr = data.fit_prior(); KS = json.load(open('out/kappa.json'))['kstar'][task]; out = []; AU = {}
psnr = lambda p, q: -10 * np.log10(np.mean((np.clip(p, 0, 1) - q) ** 2))
for ii, (n, x) in enumerate(data.load(ds)):
    op, s = data.task(task, x.shape); z = np.load(f'out/xhat/{task}_{ds}_{n}.npz'); s2 = s * np.sqrt(5)
    A = AU.setdefault(x.shape, audit.Auditor(op, data.prior_spectrum(x.shape, *pr), s2))
    for r in [k for k in z.files if k not in ('x', 'y', 'y1', 'y2')]:
        xh = z[r].astype(float); C = A.claims(xh); T = np.concatenate(A.stat(C, z['y2'].astype(float))); cat = lambda k: np.concatenate([c[k] for c in C]); m = len(C[0]['v'])
        th, a = A.truth(C, x)
        lab0 = audit.decide(T, *[cat(q) for q in ('n2', 'sd', 'g', 'rms', 'vis')], s2)[0].reshape(3, m); labk = audit.decide(T, *[cat(q) for q in ('n2', 'sd', 'g', 'rms', 'vis')], s2, kappa=KS)[0].reshape(3, m)
        full = lambda L: [np.where(l == 1, 1, -1) for l in L]
        out.append(dict(task=task, ds=ds, img=ii, rest=r, psnr=psnr(xh, x), ref=psnr(audit.gate(xh, C, lab0, A), x), cert0=psnr(audit.gate(xh, C, full(lab0), A), x), certk=psnr(audit.gate(xh, C, full(labk), A), x),
                        oracle=psnr(audit.gate(xh, C, [np.where(q <= .5, -1, 1) for q in a], A), x), nref=int((lab0 == -1).sum())))
json.dump(out, open(f'out/gate_{task}_{ds}.json', 'w')); print('done')
