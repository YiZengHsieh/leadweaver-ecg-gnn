"""Twenty other ways to decide which detail to trust, scored on the same claims as WITNESS.
Thresholds of score-based methods are set on BSD-cal so that the pooled image-level FDP there is at most q."""
import sys, os, json, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..')); warnings.filterwarnings('ignore')
import numpy as np
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from witness import evaluate as E, audit
Q = .1; KS = json.load(open('out/kappa.json'))['kstar']; TASKS = ('sr', 'deblur', 'denoise')
names = {'sr': 'Set12', 'deblur': 'Set12', 'denoise': 'Set12'}
SC = {'Claimed energy': ('rms', 1), 'Sharpness (gradient)': ('f_grad', 1), 'Kurtosis': ('f_kurt', 1), 'Visibility': ('vis', 1), 'Planned margin': ('margin', 1),
      'Residual energy': ('f_res', -1), 'Relative residual': ('f_resrel', -1), 'Correlation, Wiener ref.': ('f_corrW', 1), 'SSIM, Wiener ref.': ('f_ssim', 1),
      'Correlation, ensemble': ('f_corrE', 1), 'Projection, ensemble': ('f_projE', 1), 'Parametric bootstrap': ('f_pb', -1), 'Equivariant bootstrap': ('f_eb', -1)}
FE = ['rms', 'f_grad', 'f_kurt', 'vis', 'margin', 'f_res', 'f_resrel', 'f_corrW', 'f_ssim', 'f_corrE', 'f_projE', 'f_pb', 'f_eb', 'band', 'zf', 'g']
def prep(t, ds):
    d = E.load(f'out/{t}_{ds}'); d['margin'] = np.clip(.5 * d['n2'] / (d['s2'] * d['sd']), -50, 50); d['zf'] = np.clip((d['Tf'] - .5 * d['n2']) / (d['s'] * d['sd']), -50, 50)
    gp = np.load(f'out/gp_{t}_{ds}.npy') if os.path.exists(f'out/gp_{t}_{ds}.npy') else None
    if gp is not None: d['gp'] = np.nan_to_num((gp[0] - .5) / gp[1])
    d['ok'] = d['rms'] >= 1 / 255; d['g'] = np.minimum(d['g'], 50); return d
def cal_thr(s, bad):
    o = np.argsort(-s); f = np.cumsum(bad[o]) / np.arange(1, len(s) + 1); k = np.nonzero(f <= Q)[0]
    return s[o[k[-1]]] if len(k) else np.inf
def score(d, sel): 
    r = []
    for i, _, m in E.groups(d):
        c = sel & m & d['ok']; b = d['a'] <= .5
        r.append((np.sum(c & b) / max(c.sum(), 1), np.sum(c & ~b) / max(np.sum(m & d['ok'] & ~b), 1), c.sum(), i))
    r = np.array(r); rid = np.array([k for _, k, _ in E.groups(d)]); worst = max(r[rid == k, 0].mean() for k in np.unique(rid)); im = np.array([r[r[:, 3] == i, :2].mean(0) for i in np.unique(r[:, 3])])
    return r[:, 0].mean(), r[:, 1].mean(), worst, im[:, 0].std(ddof=1) / np.sqrt(len(im))
res = {}
for t in TASKS:
    c, d = prep(t, 'BSD-cal'), prep(t, names[t]); X = lambda u: np.nan_to_num(np.stack([u[k] for k in FE], 1), posinf=50, neginf=-50); ok = c['ok']; y = c['a'] <= .5; yy = d['a'][d['ok']] > .5
    R = res[t] = {}
    def put(n, sel, s=None, kind=''): R[n] = [*map(float, score(d, sel)), float(roc_auc_score(yy, s[d['ok']])) if s is not None else None, kind]
    for n, (k, sg) in SC.items(): put(n, sg * d[k] >= cal_thr(sg * c[k][ok], y[ok]), sg * d[k], 'calibrated')
    for n, M in (('Logistic regression', make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))), ('Gradient boosting', HistGradientBoostingClassifier(random_state=0))):
        # out-of-fold scores (by image) for the threshold, full fit for the test set
        F = X(c)[ok]; L = ~y[ok]; g = c['img'][ok].astype(int) % 4; oof = np.zeros(len(L))
        for f in range(4): M.fit(F[g != f], L[g != f]); oof[g == f] = M.predict_proba(F[g == f])[:, 1]
        th = cal_thr(oof, ~L); M.fit(F, L); s = M.predict_proba(X(d))[:, 1]; put(n, s >= th, s, 'trained')
    put('Wiener posterior', norm.sf(d['gp']) <= Q, d['gp'], 'model')
    def fam(stat, sig, rule, kappa=0.): 
        L = np.zeros(len(d['a']))
        for _, _, m in E.groups(d): L[m] = E.label(d, m, stat=stat, sig=sig, rule=rule, kappa=kappa)[0]
        return L == 1
    put('Data reuse, input, BH', fam('T1', 's1', 'bh'), None, 'reuse'); put('Data reuse, full, BH', fam('Tf', 's', 'bh'), None, 'reuse'); put('Data reuse, full, Bonf.', fam('Tf', 's', 'bonf'), None, 'reuse')
    put('Withheld, uncorrected', fam('T2', 's2', 'none'), None, 'withheld')
    zz = (d['T2'] - .5 * d['n2']) / (d['s2'] * d['sd']); zz = np.where(d['n2'] > 0, zz, -50)
    for n, ru, k in (('WITNESS (BH)', 'bh', 0.), ('WITNESS (BY)', 'by', 0.), ('WITNESS (e-BH)', 'ebh', 0.), ('WITNESS-I (BH)', 'bh', KS[t]), ('WITNESS-I (e-BH)', 'ebh', KS[t])): put(n, fam('T2', 's2', ru, k), zz, 'ours')
json.dump(res, open('out/baselines.json', 'w'), indent=1)
# leave-one-restorer-out: calibration claims come from all other restorers; also calibration on another operator
loro = {}
def fit(c, ok, d):
    F, L = X(c)[ok], c['a'][ok] > .5; g = c['img'][ok].astype(int) % 4; oof = np.zeros(len(L)); M = lambda: HistGradientBoostingClassifier(random_state=0)
    for f in range(4): oof[g == f] = M().fit(F[g != f], L[g != f]).predict_proba(F[g == f])[:, 1]
    return M().fit(F, L).predict_proba(X(d))[:, 1] >= cal_thr(oof, ~L)
def pick(d, sel, i): 
    v = []
    for _, r, m in E.groups(d):
        if r == i: c = sel & m & d['ok']; b = d['a'] <= .5; v.append((np.sum(c & b) / max(c.sum(), 1), np.sum(c & ~b) / max(np.sum(m & d['ok'] & ~b), 1)))
    return [float(q) for q in np.mean(v, 0)]
for t in TASKS:
    c, d = prep(t, 'BSD-cal'), prep(t, names[t]); o = prep(TASKS[(TASKS.index(t) + 1) % 3], 'BSD-cal'); so = fit(o, o['ok'], d); loro[t] = {}
    W = np.zeros(len(d['a'])); W1 = W.copy()
    for _, _, m in E.groups(d): W[m] = E.label(d, m)[0]; W1[m] = E.label(d, m, kappa=KS[t])[0]
    for i, r in enumerate(d['rests']):
        k = c['ok'] & (c['rest'] != i); l = fit(c, k, d); sg, f = -1, 'f_pb'; th = cal_thr(-c['f_pb'][k], (c['a'] <= .5)[k]); loro[t][str(r)] = dict(gb=pick(d, l, i), pb=pick(d, -d['f_pb'] >= th, i), other=pick(d, so, i), wit=pick(d, W == 1, i), witI=pick(d, W1 == 1, i))
json.dump(loro, open('out/loro.json', 'w'), indent=1)
for t in loro:
    for r, v in loro[t].items(): print(t, r, {k: np.round(q, 3).tolist() for k, q in v.items()})
for n in res['sr']: print(f'{n:26s}', ' | '.join(f'{res[t][n][0]:.3f} {res[t][n][2]:.3f} {res[t][n][1]:.3f} {res[t][n][4] if res[t][n][4] else 0:.3f}' for t in TASKS))
