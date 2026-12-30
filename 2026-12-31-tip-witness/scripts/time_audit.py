"""Wall-clock time of the audit alone (set-up excluded and reported separately)."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from witness import data, ops, audit
pr = data.fit_prior(); x = data.load('Set12')[0][1]; R = {}
for t in ('sr', 'deblur'):
    op, s = data.task(t, x.shape); S = data.prior_spectrum(x.shape, *pr); s2 = s * 5 ** .5; t0 = time.time(); A = audit.Auditor(op, S, s2); R[t + '_setup'] = time.time() - t0
    y = op.K(x); xh = ops.wiener(op, y, S, s ** 2); L = []
    for _ in range(20):
        t0 = time.time(); C = A.claims(xh); T = np.concatenate(A.stat(C, y)); cat = lambda k: np.concatenate([c[k] for c in C]); audit.decide(T, *[cat(k) for k in ('n2', 'sd', 'g', 'rms', 'vis')], s2); L.append(time.time() - t0)
    R[t] = float(np.median(L))
R['audit'] = f"{max(R['sr'], R['deblur']):.2f}"; json.dump(R, open('out/timing.json', 'w')); print(R)
