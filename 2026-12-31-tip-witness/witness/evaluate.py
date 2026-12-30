"""Pooled per-restoration decisions and error rates from saved claim tables."""
import numpy as np
from .audit import decide


def load(stem):
    z = np.load(stem + '.npz'); return {k: z[k] for k in z.files}


def groups(d):
    key = d['img'].astype(int) * 100 + d['rest'].astype(int)
    for k in np.unique(key): yield k // 100, k % 100, key == k


def label(d, m, stat='T2', sig=None, **kw):
    s = float((d[sig] if sig else d['s2'])[m][0])
    return decide(d[stat][m], *[d[q][m] for q in ('n2', 'sd', 'g', 'rms', 'vis')], s, **kw)


def rates(lab, th, a, tau=.5):
    """FDP (0 when nothing is certified), counts and power, at both levels."""
    c, r, ok = lab == 1, lab == -1, np.isfinite(lab); f = lambda n, dd: n / max(dd, 1)
    return dict(claims=ok.sum(), cert=c.sum(), ref=r.sum(), und=(lab == 0).sum(),
                fdp_t=f((c & (th <= tau)).sum(), c.sum()), fdp_a=f((c & (a <= tau)).sum(), c.sum()),
                pow_a=f((c & (a > tau)).sum(), (ok & (a > tau)).sum()),
                rfdp_t=f((r & (th > tau)).sum(), r.sum()), rfdp_a=f((r & (a > tau)).sum(), r.sum()),
                rpow_a=f((r & (a <= tau)).sum(), (ok & (a <= tau)).sum()), bad=f((ok & (a <= tau)).sum(), ok.sum()),
                bad_t=f((ok & (th <= tau)).sum(), ok.sum()))


def sweep(d, **kw): return [dict(img=i, rest=r, **rates(label(d, m, **kw)[0], d['th'][m], d['a'][m], kw.get('tau', .5))) for i, r, m in groups(d)]
def mean(rs, k): return float(np.mean([r[k] for r in rs]))
