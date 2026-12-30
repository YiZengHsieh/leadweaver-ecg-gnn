"""All result figures, drawn from the saved outputs."""
import sys, os, json, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..')); warnings.filterwarnings('ignore')
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from collections import defaultdict
from scipy.stats import norm
from witness import data, ops, audit, evaluate as E
from witness.ops import apply_spec
OUT = os.environ.get('FIGDIR', 'paper/figures'); KS = json.load(open('out/kappa.json'))['kstar']; pr = data.fit_prior()
plt.rcParams.update({'pdf.fonttype': 42, 'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'legend.frameon': False, 'legend.fontsize': 7, 'lines.linewidth': 1.4, 'axes.titlesize': 8})
GR, RD, GY, BL, OR = '#2e7d4f', '#b3261e', '#8a8a8a', '#1f5fa8', '#d07a00'; TC = {'sr': BL, 'deblur': OR, 'denoise': GR, 'mri': '#7a4ea3'}; TN = {'sr': 'SR ×4', 'deblur': 'Deblurring', 'denoise': 'Denoising', 'mri': 'MRI'}; MK = {'sr': 'o', 'deblur': 's', 'denoise': '^', 'mri': 'D'}
save = lambda f, n: (f.savefig(f'{OUT}/{n}', dpi=170, bbox_inches='tight', pad_inches=.02), plt.close(f))
AU = {}
def audit_one(task, ds, idx, rest, kappa=None):
    n, x = data.load(ds)[idx]; z = np.load(f'out/xhat/{task}_{ds}_{n}.npz'); op, s = data.task(task, x.shape); s2 = s * 5 ** .5; k = (task, x.shape)
    if k not in AU: AU[k] = audit.Auditor(op, data.prior_spectrum(x.shape, *pr), s2)
    A = AU[k]; xh = z[rest].astype(float); C = A.claims(xh); cat = lambda q: np.concatenate([c[q] for c in C]); m = len(C[0]['v']); D = lambda st, y, sg, kap: audit.decide(np.concatenate(A.stat(C, y.astype(float))), *[cat(q) for q in ('n2', 'sd', 'g', 'rms', 'vis')], sg, kappa=kap)[0].reshape(3, m)
    th, a = A.truth(C, x); return dict(name=n, x=x, z=z, xh=xh, lab=D('T', z['y2'], s2, KS[task] if kappa is None else kappa), reuse=D('T', z['y1'], s * 1.25 ** .5, 0.), a=np.array(a), C=C, A=A, y=z['y'])
def overlay(ax, im, lab, w=16):
    ax.imshow(im, cmap='gray', vmin=0, vmax=1); H, W = im.shape; L = lab.reshape(H // w, W // w)
    rgb = np.zeros(L.shape + (4,))
    for v, c in ((1, GR), (-1, RD), (0, '#e0a800')): rgb[L == v] = [*matplotlib.colors.to_rgb(c), .38]
    ax.imshow(rgb, extent=(-.5, W - .5, H - .5, -.5), interpolation='nearest')
def clean(ax): ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
truth = lambda r, j: np.where(np.isnan(r['lab'][j]), np.nan, np.where(r['a'][j] > .5, 1, -1))

def teaser():
    r = audit_one('sr', 'Set12', 4, 'ESRGAN'); q = audit_one('sr', 'Set12', 4, 'SwinIR'); f, ax = plt.subplots(2, 5, figsize=(7.16, 3.05), gridspec_kw=dict(wspace=.03, hspace=.16))
    for k, (u, n) in enumerate(((q, 'SwinIR'), (r, 'ESRGAN'))):
        P = [(u['xh'], None, n + ' output'), (u['xh'], u['reuse'][1], 'test on own input'), (u['xh'], u['lab'][1], 'WITNESS, middle band'), (u['xh'], u['lab'][2], 'WITNESS, fine band'), (u['xh'], truth(u, 1), 'truth, middle band')]
        for a, (im, l, t) in zip(ax[k], P):
            (a.imshow(im, cmap='gray', vmin=0, vmax=1) if l is None else overlay(a, im, l)); clean(a); a.set_title(t, pad=2, fontsize=7.6)
    save(f, 'teaser.pdf')

def reuse():
    d = sum((json.load(open(f'out/mc_{t}_base.json')) for t in ('sr', 'deblur', 'denoise')), []); f, ax = plt.subplots(1, 3, figsize=(7.16, 2.0), gridspec_kw=dict(width_ratios=[1.5, 1, 1], wspace=.35))
    g = defaultdict(list)
    for r in d: g[r['task'], r['rest'], r['stat'], r['rule'], r['kappa']].append(r['fdp_t'])
    keys = [(t, r) for t in ('sr', 'deblur', 'denoise') for r in dict.fromkeys(k[1] for k in g if k[0] == t)]; X = np.arange(len(keys))
    for o, (st, c, l) in enumerate((('T1', RD, "restorer's input $y_1$"), ('Tf', OR, 'full data $y$'), ('T2', GR, 'withheld $y_2$'))): ax[0].bar(X + (o - 1) * .27, [100 * np.mean(g[(*k, st, 'bh', 0.)]) for k in keys], .25, color=c, label=l)
    ax[0].axhline(10, color='k', lw=.8, ls='--'); ax[0].text(-.5, 11.2, 'nominal', ha='left', fontsize=6.5); ax[0].set_xticks(X); ax[0].set_xticklabels([k[1] for k in keys], rotation=55, ha='right', fontsize=6.3); ax[0].set_ylabel('measurement-level FDR (%)'); ax[0].legend(loc='upper left', ncol=1, fontsize=6.3, title='BH test on', title_fontsize=6.5); ax[0].set_ylim(0, 85)
    for t, (lo, hi) in {'SR': (-.6, 0), 'Deblurring': (0, 0), 'Denoising': (0, 0)}.items(): pass
    for a, (st, sg, ti) in zip(ax[1:], (('T1', 's1', 'tested on $y_1$'), ('T2', 's2', 'tested on $y_2$'))):
        for t in ('sr', 'deblur', 'denoise', 'mri'):
            u = E.load(f'out/{t}_' + ('Brain' if t == 'mri' else 'Set12')); m = u['rms'] >= 1 / 255; zz = ((u[st] - u['th'] * u['n2']) / (u[sg] * u['sd']))[m]; zz = np.sort(zz[np.isfinite(zz)]); p = np.linspace(.001, .999, 200); a.plot(norm.ppf(p), np.quantile(zz, p), color=TC[t], label=TN[t])
        a.plot([-3.2, 3.2], [-3.2, 3.2], 'k--', lw=.8); a.set_xlabel('standard normal quantile'); a.set_title(ti); a.set_xlim(-3.2, 3.2)
    ax[1].set_ylabel('quantile of centered statistic'); ax[1].set_ylim(-4, 14); ax[2].set_ylim(-4, 4); ax[2].legend(); save(f, 'reuse.pdf')

def kappa_fig():
    f, ax = plt.subplots(1, 3, figsize=(7.16, 1.85), gridspec_kw=dict(wspace=.36)); ks = np.array([0, .25, .5, .75, 1, 1.25, 1.5, 2])
    for t, ds in (('sr', 'Set12'), ('deblur', 'Set12'), ('denoise', 'Set12'), ('mri', 'Brain')):
        d = E.load(f'out/{t}_{ds}'); R = [E.sweep(d, kappa=k) for k in ks]; ax[0].plot(ks, [100 * E.mean(r, 'fdp_a') for r in R], color=TC[t], marker=MK[t], ms=3, label=TN[t]); ax[1].plot(ks, [100 * E.mean(r, 'pow_a') for r in R], color=TC[t], marker=MK[t], ms=3)
        i0 = list(ks).index(KS[t]); [ax[q].plot(KS[t], 100 * E.mean(R[i0], f_), marker='o', ms=7, mfc='none', color=TC[t], ls='') for q, f_ in ((0, 'fdp_a'), (1, 'pow_a'))]
        ed = np.linspace(-.1, 1.1, 13); m = d['rms'] >= 1 / 255; b = np.digitize(np.clip(d['vis'], -.099, 1.099), ed); ax[2].plot((ed[1:] + ed[:-1]) / 2, [np.sqrt(np.mean((d['th'] - d['a'])[m & (b == i) & (d['vis'] > .02)] ** 2)) if (m & (b == i) & (d['vis'] > .02)).sum() > 20 else np.nan for i in range(1, 13)], color=TC[t], marker=MK[t], ms=3)
    ax[0].axhline(10, color='k', ls='--', lw=.8); ax[0].set_ylabel('image-level FDP (%)'); ax[1].set_ylabel('certified share of\nsupported claims (%)'); ax[0].set_xlabel(r'$\kappa$'); ax[1].set_xlabel(r'$\kappa$'); ax[0].legend(); ax[2].set_yscale('log'); ax[2].set_xlabel(r'visibility $\rho_b$'); ax[2].set_ylabel(r'RMS of $\theta_b-a_b$'); save(f, 'kappa.pdf')

def bands():
    f, ax = plt.subplots(1, 4, figsize=(7.16, 1.95), sharey=True, gridspec_kw=dict(wspace=.08, width_ratios=[9, 6, 6, 4]))
    for a, (t, ds) in zip(ax, (('sr', 'Set12'), ('deblur', 'Set12'), ('denoise', 'Set12'), ('mri', 'Brain'))):
        d = E.load(f'out/{t}_{ds}'); L = np.full(len(d['a']), np.nan)
        for _, _, m in E.groups(d): L[m] = E.label(d, m, kappa=KS[t])[0]
        for i, r in enumerate(d['rests']):
            for j in range(3):
                m = (d['rest'] == i) & (d['band'] == j) & np.isfinite(L); n = max(m.sum(), 1); c, rf = (L[m] == 1).sum() / n, (L[m] == -1).sum() / n; X = i + (j - 1) * .28
                a.bar(X, 100 * c, .25, color=GR); a.bar(X, 100 * (1 - c - rf), .25, bottom=100 * c, color='#ead9a0'); a.bar(X, 100 * rf, .25, bottom=100 * (1 - rf), color=RD); a.plot([X - .12, X + .12], [100 * np.mean(d['a'][m] > .5)] * 2, 'k', lw=1.1)
        a.set_xticks(range(len(d['rests']))); a.set_xticklabels(d['rests'], rotation=55, ha='right', fontsize=6.5); a.set_title(TN[t]); a.set_ylim(0, 100)
    ax[0].set_ylabel('share of claims (%)'); h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GR, '#ead9a0', RD)] + [plt.Line2D([], [], color='k')]; f.legend(h, ['certified', 'undecided', 'refuted', 'supported in truth'], loc='lower center', bbox_to_anchor=(.5, .97), ncol=4); save(f, 'bands.pdf')

def gallery(name, items):
    f, ax = plt.subplots(len(items), 6, figsize=(7.16, 1.24 * len(items)), gridspec_kw=dict(wspace=.03, hspace=.05))
    for k, (t, ds, i, r, j) in enumerate(items):
        u = audit_one(t, ds, i, r); xx, xh = u['x'], u['xh']
        if xx.shape[1] > xx.shape[0]: u = {**u}; 
        c = min(xx.shape); s = slice(0, c); w = xx.shape[1] // 16; sq = lambda l: l.reshape(-1, w)[:c // 16, :c // 16].ravel(); y = u['y'] if u['y'].shape != xx.shape else u['y'][:c, :c]
        P = [(xx[s, s], None), (np.clip(y, 0, 1), None), (xh[s, s], None), (xh[s, s], sq(u['reuse'][j])), (xh[s, s], sq(u['lab'][j])), (xh[s, s], sq(truth(u, j)))]
        for a, (im, l) in zip(ax[k], P): (a.imshow(im, cmap='gray', vmin=0, vmax=1) if l is None else overlay(a, im, l)); clean(a)
        ax[k, 0].set_ylabel(f"{ds} {u['name'].replace('test0','').replace('kodim','').replace('slice','')}\n{r}\n{['coarse','middle','fine'][j]} band", fontsize=6.6)
    for a, h in zip(ax[0], ('scene', 'measurement', 'restoration', 'test on own input', 'WITNESS', 'truth')): a.set_title(h, pad=2)
    save(f, name)

def planted():
    f, ax = plt.subplots(1, 3, figsize=(7.16, 1.8), sharey=True, gridspec_kw=dict(wspace=.1)); X = np.arange(4)
    T = [('sr', 'Set12'), ('deblur', 'Set12'), ('denoise', 'Set12'), ('mri', 'Brain')]
    for j, a in enumerate(ax):
        for o, (k, kc, c, l) in enumerate((('n', 'ref', RD, 'planted, refuted'), ('n', 'cert', '#e39a94', 'planted, certified'), ('ng', 'gcert', GR, 'genuine, certified'), ('ng', 'gref', '#9ccfb0', 'genuine, refuted'))):
            v = []
            for t, ds in T: r = [q for q in json.load(open(f'out/planted_{t}_{ds}.json')) if q['band'] == j and q['kappa'] == 0]; v.append(100 * sum(q[kc] for q in r) / max(sum(q[k] for q in r), 1))
            b = a.bar(X + (o - 1.5) * .2, v, .18, color=c, label=l)
        a.set_xticks(X); a.set_xticklabels(['SR ×4', 'Deblur', 'Denoise', 'MRI'], fontsize=7); a.set_title(['coarse', 'middle', 'fine'][j] + ' band')
    ax[0].set_ylabel('share (%)'); ax[0].set_ylim(0, 100); f.legend(*ax[0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(.5, .98), ncol=4); save(f, 'planted.pdf')

def alpha():
    A = (.25, .5, 1, 2); f, ax = plt.subplots(1, 2, figsize=(3.5, 1.75), gridspec_kw=dict(wspace=.62))
    for t, R in (('sr', ('Wiener', 'SwinIR', 'BSRGAN')), ('deblur', ('Wiener', 'TV', 'PnP-IRCNN')), ('denoise', ('TV', 'BM3D', 'IRCNN'))):
        P0 = {(m['img'], m['rest']): m['psnr'] for m in json.load(open(f'out/{t}_Set12_a0.json'))}; dp, pw = [], []
        for al in A:
            tag = '' if al == .5 else f'_a{al:g}'; d = E.load(f'out/{t}_Set12{tag}'); mm = json.load(open(f'out/{t}_Set12{tag}.json')); dp.append(np.mean([P0[m['img'], m['rest']] - m['psnr'] for m in mm if m['rest'] in R])); idx = [list(d['rests']).index(r) for r in R]; pw.append(100 * np.mean([q['pow_a'] for q in E.sweep(d, kappa=0.) if q['rest'] in idx]))
        ax[0].plot(A, dp, color=TC[t], marker=MK[t], ms=3, label=TN[t]); ax[1].plot(A, pw, color=TC[t], marker=MK[t], ms=3)
    for a in ax: a.set_xscale('log', base=2); a.set_xticks(A); a.set_xticklabels(['1/4', '1/2', '1', '2']); a.set_xlabel(r'$\alpha$')
    ax[0].set_ylabel('PSNR loss of the\nrestoration (dB)'); ax[1].set_ylabel('certified share of\nsupported claims (%)'); ax[0].legend(); save(f, 'alpha.pdf')

def gate():
    f, a = plt.subplots(figsize=(3.5, 2.1)); X = []; c = []
    for t, ds in (('sr', 'Set12'), ('sr', 'Kodak24'), ('deblur', 'Set12'), ('deblur', 'BSD24'), ('denoise', 'Set12'), ('denoise', 'Kodak24'), ('mri', 'Brain')):
        g = json.load(open(f'out/gate_{t}_{ds}.json')); d = E.load(f'out/{t}_{ds}')
        for i, r in enumerate(dict.fromkeys(q['rest'] for q in g)):
            L = [q for q in g if q['rest'] == r]; m = (d['rest'] == i) & (d['rms'] >= 1 / 255); X.append((100 * np.mean(d['a'][m] <= .5), np.mean([q['certk'] - q['psnr'] for q in L]))); a.scatter(*X[-1], color=TC[t], marker=MK[t], s=14, label=TN[t] if i == 0 and ds in ('Set12', 'Brain') else None)
            if r in ('ESRGAN', 'BSRGAN', 'Real-ESRGAN', 'RL') and ds == 'Set12': a.annotate(r, X[-1], fontsize=6.3, xytext={'ESRGAN': (4, -7), 'BSRGAN': (-6, -9), 'Real-ESRGAN': (-6, 5), 'RL': (-10, 3)}[r], textcoords='offset points')
    a.axhline(0, color='k', lw=.7); a.set_xlabel('unsupported claims of the restorer (%)'); a.set_ylabel('PSNR change when only\ncertified detail is shown (dB)'); a.legend(); save(f, 'gate.pdf')

def robust():
    f, ax = plt.subplots(1, 3, figsize=(7.16, 1.8), gridspec_kw=dict(wspace=.36))
    for t, ls in (('denoise', '-'), ('deblur', '--')):
        d = [r for r in json.load(open(f'out/mc_{t}_sigma.json')) if r['kappa'] == 0]; F = sorted({r['fac'] for r in d})
        for ru, c in (('bh', BL), ('by', GR), ('ebh', OR)):
            v = [[r for r in d if r['fac'] == x and r['rule'] == ru] for x in F]; ax[0].plot(F, [100 * np.mean([r['fdp_t'] for r in q]) for q in v], color=c, ls=ls, marker=MK[t], ms=3, label=f"{dict(bh='BH',by='BY',ebh='e-BH')[ru]}, {TN[t].lower()}"); ax[1].plot(F, [100 * np.mean([r['pow_a'] for r in q]) for q in v], color=c, ls=ls, marker=MK[t], ms=3)
    ax[0].axhline(10, color='k', ls=':', lw=.8); ax[0].set_ylabel('measurement-level FDR (%)'); ax[1].set_ylabel('certified share (%)'); [a.set_xlabel(r'assumed / true $\sigma$') for a in ax[:2]]; ax[0].legend(fontsize=6); ax[0].set_ylim(0, 17)
    for v, c in (('w8', BL), ('default', 'k'), ('w32', GR), ('orient2', OR), ('orient4', RD), ('matched', '#7a4ea3')):
        q = [r for t in ('sr', 'deblur', 'denoise') for r in json.load(open(f'out/abl_{t}_Set12.json')) if r['var'] == v and r['tau'] == .5 and r['kappa'] == 0]; ax[2].scatter(100 * np.mean([r['cov'] for r in q]), 100 * np.mean([r['fdp_a'] for r in q]), color=c, s=20, label=dict(w8='window 8', default='default', w32='window 32', orient2='2 orientations', orient4='4 orientations', matched='no inversion')[v])
    ax[2].set_xlabel('certified share of detail energy (%)'); ax[2].set_ylabel('image-level FDP (%)'); ax[2].legend(fontsize=6); save(f, 'robust.pdf')

if __name__ == '__main__':
    G = dict(teaser=teaser, reuse=reuse, kappa=kappa_fig, bands=bands, planted=planted, alpha=alpha, gate=gate, robust=robust,
             gal1=lambda: gallery('gallery_main.pdf', [('sr', 'Kodak24', 18, 'Real-ESRGAN', 1), ('sr', 'Set12', 5, 'BSRGAN', 1), ('deblur', 'BSD24', 2, 'RL', 2), ('denoise', 'Kodak24', 7, 'DRUNet', 2), ('mri', 'Brain', 5, 'Zero-filled', 2)]),
             gal2=lambda: gallery('gallery_supp1.pdf', [('sr', 'Set12', 3, 'ESRGAN', 1), ('sr', 'Set12', 6, 'SwinIR', 1), ('sr', 'Kodak24', 0, 'BSRGAN', 1), ('sr', 'Kodak24', 4, 'PnP-DRUNet', 1), ('deblur', 'Set12', 2, 'PnP-BM3D', 1), ('deblur', 'BSD24', 9, 'PnP-IRCNN', 1)]),
             gal3=lambda: gallery('gallery_supp2.pdf', [('deblur', 'BSD24', 15, 'TV', 1), ('denoise', 'Set12', 0, 'NLM', 2), ('denoise', 'Kodak24', 22, 'BM3D', 2), ('denoise', 'Set12', 9, 'TV', 2), ('mri', 'Brain', 2, 'TV', 2), ('mri', 'Brain', 8, 'PnP-DRUNet', 1)]))
    for n in (sys.argv[1:] or G): G[n](); print(n)
