"""Monte-Carlo error rates over repeated noise draws, incl. naive reuse, noise-level error and Poisson data.
usage: run_mc.py TASK MODE REPS   MODE in base,sigma,poisson,kernel"""
import sys, os, json, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..')); warnings.filterwarnings('ignore')
import numpy as np, torch
from witness import data, ops, audit, restorers, evaluate as E
torch.set_num_threads(1); task, mode, reps = sys.argv[1], sys.argv[2], int(sys.argv[3])
pr = data.fit_prior(); imgs = [data.load('Set12')[i] for i in (3, 6, 8)]; reg = restorers.registry(task)
R = {k: v for k, v in reg.items() if k in ('Wiener', 'TV', 'IRCNN', 'PnP-IRCNN', 'RL', 'Bicubic')}
R['Light'] = lambda op, y, s, S: ops.wiener(op, y, S, (.5 * s) ** 2)          # deliberately under-regularised
out = []; op, s = data.task(task, (256, 256)); S = data.prior_spectrum((256, 256), *pr); al = .5
facs = (.8, .9, 1., 1.1, 1.25) if mode == 'sigma' else (1.,)
AU = {f: audit.Auditor(op, S, f * s * np.sqrt(1 + al ** -2)) for f in facs}; AF = audit.Auditor(op, S, s) if mode == 'base' else None
opk = op
if mode == 'kernel': opk = ops.Blur((256, 256), data.kernel(0) + 0.05 * np.roll(data.kernel(0), 2, 1))
for rep in range(reps):
    for ii, (n, x) in enumerate(imgs):
        rng = np.random.default_rng([rep, ii, 5])
        if mode == 'poisson':
            peak = 60.; wf = al ** 2 / (1 + al ** 2)                 # withheld fraction
            c = rng.poisson(peak * np.maximum(op.K(x), 0)); c2 = rng.binomial(c, wf)
            y1, y2 = (c - c2) / peak / (1 - wf), c2 / peak / wf; mu = max(y1.mean(), 1e-3)
            s1, s2 = np.sqrt(mu / peak / (1 - wf)), np.sqrt(mu / peak / wf); Aq = audit.Auditor(op, S, s2)
            y = c / peak
        else:
            y = opk.K(x) + op.noise(rng, s)
        for f in facs:
            if mode != 'poisson': y1, y2, s1, s2 = audit.thin(y, op, f * s, al, np.random.default_rng([rep, ii, 6])); Aq = AU[f]
            for r, fn in R.items():
                xh = np.asarray(fn(op, y1, s1, S), float); C = Aq.claims(xh); th, a = Aq.truth(C, x)
                cat = lambda k: np.concatenate([c[k] for c in C]); th, a = np.concatenate(th), np.concatenate(a)
                T = {'T2': np.concatenate(Aq.stat(C, y2))}; sd = cat('sd')
                if mode == 'poisson':                                # plug-in noise level from the restoration (y1 only)
                    V = np.maximum(op.K(xh), 1e-3) / peak / wf       # local-mean approximation
                    loc = [np.sqrt(audit.blocks(V, 16).mean(1))] * 3; sd = sd * np.concatenate(loc) / s2
                rules = [('T2', q) for q in ('bh', 'by', 'ebh', 'none')]
                if mode == 'base': T['T1'] = np.concatenate(Aq.stat(C, y1)); T['Tf'] = np.concatenate(Aq.stat(C, y)); rules += [('T1', 'bh'), ('Tf', 'bh')]
                for st, q in rules:
                    sg = {'T2': s2, 'T1': s1, 'Tf': s}[st]
                    for kap in ((0., 1.) if st == 'T2' and q == 'bh' else (0.,)):
                        l = audit.decide(T[st], cat('n2'), sd, cat('g'), cat('rms'), cat('vis'), sg, kappa=kap, rule=q, snr0=1.)[0]
                        out.append(dict(task=task, mode=mode, fac=f if mode != 'poisson' else 1., rest=r, img=ii, rep=rep, stat=st, rule=q, kappa=kap, **{k: float(v) for k, v in E.rates(l, th, a).items()}))
os.makedirs('out', exist_ok=True); json.dump(out, open(f'out/mc_{task}_{mode}.json', 'w')); print('done', task, mode)
