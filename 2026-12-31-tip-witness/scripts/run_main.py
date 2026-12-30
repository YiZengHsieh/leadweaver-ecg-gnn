"""Main experiment: thin, restore from y1, compute every claim's statistics, oracle values and baseline features.
usage: run_main.py TASK DATASET [--n N] [--boot] [--alpha A] [--only r1,r2] [--tag T]"""
import sys, os, argparse, time, json, warnings, zlib
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..')); warnings.filterwarnings('ignore')
import numpy as np, torch
from witness import data, ops, audit, restorers
from witness.ops import apply_spec
from witness.audit import blocks

ap = argparse.ArgumentParser(); ap.add_argument('task'); ap.add_argument('ds'); ap.add_argument('--n', type=int, default=999)
ap.add_argument('--boot', action='store_true'); ap.add_argument('--alpha', type=float, default=.5); ap.add_argument('--only', default='')
ap.add_argument('--tag', default=''); ap.add_argument('--threads', type=int, default=2); a = ap.parse_args()
torch.set_num_threads(a.threads); W = 16; pr = data.fit_prior(); rows = {}; meta = []; aud = {}
OUT = os.environ.get('WITNESS_OUT', 'out'); os.makedirs(f'{OUT}/xhat', exist_ok=True)
reg = restorers.registry(a.task); reg = {k: v for k, v in reg.items() if not a.only or k in a.only.split(',')}
psnr = lambda p, q: -10 * np.log10(np.mean((np.clip(p, 0, 1) - q) ** 2))
def add(**k):
    for q, v in k.items(): rows.setdefault(q, []).append(np.asarray(v))
def corr(v, u): return (v * u).sum(1) / np.maximum(np.sqrt((v * v).sum(1) * (u * u).sum(1)), 1e-12)

for ii, (name, x) in enumerate(data.load(a.ds)[:a.n]):
    op, s = data.task(a.task, x.shape); S = data.prior_spectrum(x.shape, *pr)
    rng = np.random.default_rng([2026, zlib.crc32(f'{a.task}{a.ds}{name}'.encode())])
    y = op.K(x) + op.noise(rng, s)
    y1, y2, s1, s2 = audit.thin(y, op, s, a.alpha, rng) if a.alpha > 0 else (y, y, s, s)
    if (x.shape, s2) not in aud: aud[x.shape, s2] = audit.Auditor(op, S, s2, W)
    A = aud[x.shape, s2]; xs = {}
    for r, f in reg.items():
        t = time.time(); xs[r] = np.asarray(f(op, y1, s1, S), float); meta.append(dict(task=a.task, ds=a.ds, img=name, rest=r, psnr=psnr(xs[r], x), sec=time.time() - t))
    np.savez_compressed(f'{OUT}/xhat/{a.task}_{a.ds}_{name}{a.tag}.npz', x=x.astype('f2'), y=y.astype('f4'), y1=y1.astype('f4'), y2=y2.astype('f4'), **{k: v.astype('f2') for k, v in xs.items()})
    ref = {'W': ops.wiener(op, y, S, s ** 2)}; Wm = lambda u: ops.wiener(op, u, S, s ** 2)
    ens = np.mean(list(xs.values()), 0)
    for ri, (r, xh) in enumerate(xs.items()):
        C = A.claims(xh); T2, T1, Tf = A.stat(C, y2), A.stat(C, y1), A.stat(C, y); th, at = A.truth(C, x)
        res = Wm(y - op.K(xh)); boots = []
        if a.boot:
            brng = np.random.default_rng([7, ii, ri])
            for b in range(4):
                fl = (lambda z: z) if b < 2 else (lambda z: z[::-1]) if b == 2 else (lambda z: z[:, ::-1])
                boots.append(fl(np.asarray(reg[r](op, op.K(fl(xh).copy()) + op.noise(brng, s1), s1, S), float)))
        gy, gx = np.gradient(xh); grad = blocks(np.hypot(gy, gx), W).mean(1)
        for j, D in enumerate(A.D):
            c = C[j]; v = c['v']; B = lambda im: blocks(apply_spec(im, D), W); w = B(ref['W']); e = B(ens); k = len(v)
            rr = B(res)
            add(img=np.full(k, ii), rest=np.full(k, ri), band=np.full(k, j), n1=c['n1'], n2=c['n2'], sd=c['sd'], g=c['g'], rms=c['rms'], vis=c['vis'],
                T2=T2[j], T1=T1[j], Tf=Tf[j], th=th[j], a=at[j], s2=np.full(k, s2), s1=np.full(k, s1), s=np.full(k, s),
                f_res=np.sqrt((rr ** 2).mean(1)), f_resrel=np.sqrt((rr ** 2).sum(1) / np.maximum(c['n1'], 1e-12)), f_corrW=corr(v, w), f_corrE=corr(v, e),
                f_projE=(v * e).sum(1) / np.maximum(c['n1'], 1e-12), f_grad=grad, f_ssim=2 * (v * w).mean(1) / ((v * v).mean(1) + (w * w).mean(1) + 9e-4 ** 1),
                f_kurt=(v ** 4).mean(1) / np.maximum((v ** 2).mean(1) ** 2, 1e-20),
                f_pb=np.sqrt(np.mean([((B(z) - v) ** 2).sum(1) for z in boots[:2]], 0) / np.maximum(c['n1'], 1e-12)) if boots else np.full(k, np.nan),
                f_eb=np.sqrt(np.mean([((B(z) - v) ** 2).sum(1) for z in boots[2:]], 0) / np.maximum(c['n1'], 1e-12)) if boots else np.full(k, np.nan))
    print(a.task, a.ds, name, flush=True)
stem = f'{OUT}/{a.task}_{a.ds}{a.tag}'
np.savez_compressed(stem + '.npz', rests=np.array(list(reg)), **{k: np.concatenate(v).astype('f4') for k, v in rows.items()})
json.dump(meta, open(stem + '.json', 'w'))
