"""LaTeX tables and number macros, generated from the saved outputs."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from collections import defaultdict
from witness import evaluate as E
O = os.environ.get('TABDIR', 'paper/tables'); os.makedirs(O, exist_ok=True); K = json.load(open('out/kappa.json')); KS = K['kstar']; M = {}
TN = {'sr': r'SR $\times4$', 'deblur': 'Deblurring', 'denoise': 'Denoising', 'mri': 'MRI'}; CF = [('sr', 'Set12'), ('sr', 'Kodak24'), ('deblur', 'Set12'), ('deblur', 'BSD24'), ('denoise', 'Set12'), ('denoise', 'Kodak24'), ('mri', 'Brain')]
def w(n, s): open(f'{O}/{n}.tex', 'w').write(s.replace('\\hline\n', '\\hline\\noalign{\\vskip 1.6pt}\n'))
p = lambda v, d=1: f'{100 * v:.{d}f}'
ALL = {}
for t, ds in CF:
    d = E.load(f'out/{t}_{ds}'); mt = json.load(open(f'out/{t}_{ds}.json')); a, b = E.sweep(d, kappa=0.), E.sweep(d, kappa=KS[t]); c = E.sweep(d, kappa=0., stat='T1', sig='s1'); e = E.sweep(d, kappa=0., stat='Tf', sig='s')
    ALL[t, ds] = dict(d=d, k0=a, ks=b, r1=c, rf=e, psnr={r: np.mean([m['psnr'] for m in mt if m['rest'] == r]) for r in d['rests']}, sec={r: np.mean([m['sec'] for m in mt if m['rest'] == r]) for r in d['rests']})
def rows(t, dss):
    s = ''
    for i, r in enumerate(ALL[t, dss[0]]['d']['rests']):
        s += r
        for ds in dss:
            A = ALL[t, ds]; g = lambda k, q: np.mean([x[q] for x in A[k] if x['rest'] == i]); n = g('ks', 'claims')
            fr = lambda k, q: np.sum([x[q] for x in A[k] if x['rest'] == i]) / np.sum([x['claims'] for x in A[k] if x['rest'] == i])
            s += f" & {A['psnr'][r]:.2f} & {n:.0f} & {p(g('ks', 'bad'))} & {p(g('r1', 'fdp_a'))} & {p(g('k0', 'fdp_a'))} & {p(fr('k0', 'cert'))} & {p(fr('k0', 'ref'))} & {p(g('ks', 'fdp_a'))} & {p(fr('ks', 'cert'))}"
        s += r' \\' + '\n'
    return s
H = lambda dss: r'\begin{tabular}{@{}l' + '|rrr|r|rrr|rr' * len(dss) + '@{}}\n\\hline\n' + ' & '.join([''] + [rf'\multicolumn{{9}}{{c}}{{{x}}}' for x in dss]) + r' \\' + '\nRestorer' + r' & PSNR & Claims & Uns. & Reuse & \multicolumn{3}{c|}{$\kappa=0$} & \multicolumn{2}{c}{$\kappa=\kappa^\ast$}'.replace('c|}{$\\kappa=0', 'c}{$\\kappa=0') * len(dss) + r' \\' + '\n' + r' & (dB) & /image & & FDP & FDP & Cert. & Ref. & FDP & Cert.' * len(dss) + r' \\ \hline' + '\n'
def big(ts, dss, name):
    s = H(dss)
    for t in ts:
        dd = dss if (t, dss[-1]) in ALL else None
        s += rf'\multicolumn{{{1 + 9 * len(dss)}}}{{@{{}}l}}{{\textit{{{TN[t]}}}}} \\' + '\n' + rows(t, dss)
    w(name, s + '\\hline\n\\end{tabular}\n')
big(['sr'], ['Set12', 'Kodak24'], 'main_sr'); big(['deblur'], ['Set12', 'BSD24'], 'main_deblur'); big(['denoise'], ['Set12', 'Kodak24'], 'main_denoise'); big(['mri'], ['Brain'], 'main_mri')
# baselines
B = json.load(open('out/baselines.json')); KD = {'calibrated': 'C', 'trained': 'T', 'model': 'M', 'reuse': 'R', 'withheld': 'W', 'ours': 'W'}; s = r'\begin{tabular}{@{}ll|rrrr|rrrr|rrrr@{}}' + '\n\\hline\n & & ' + ' & '.join(rf'\multicolumn{{4}}{{c}}{{{TN[t]}}}' for t in ('sr', 'deblur', 'denoise')) + r' \\' + '\nMethod & Type' + ' & FDP & Worst & Pow. & AUC' * 3 + r' \\ \hline' + '\n'; last = None
for n in B['sr']:
    k = B['sr'][n][5]
    if k == 'ours' and last != 'ours': s += '\\hline\n'
    s += n + ' & ' + KD[k]
    for t in ('sr', 'deblur', 'denoise'): v = B[t][n]; f = p(v[0]); f = rf'\textbf{{{f}}}' if v[0] <= .1 else f; s += f" & {f} & {p(v[2])} & {p(v[1])} & {'--' if v[4] is None or np.isnan(v[4]) else f'{v[4]:.2f}'}"
    s += r' \\' + '\n'; last = k
w('baselines', s + '\\hline\n\\end{tabular}\n')
LO = json.load(open('out/loro.json')); s = r'\begin{tabular}{@{}ll|rr|rr|rr|rr@{}}' + '\n\\hline\n' + r' & & \multicolumn{2}{c}{Trees, other} & \multicolumn{2}{c}{Trees, other} & \multicolumn{2}{c}{Bootstrap, other} & \multicolumn{2}{c}{WITNESS} \\' + '\n' + r' & & \multicolumn{2}{c}{restorers} & \multicolumn{2}{c}{operator} & \multicolumn{2}{c}{restorers} & \multicolumn{2}{c}{(BH, $\kappa=0$)} \\' + '\nTask & Restorer' + ' & FDP & Pow.' * 4 + r' \\ \hline' + '\n'
for t in LO:
    for r, v in LO[t].items(): s += f"{TN[t]} & {r}" + ''.join(f" & {(chr(92) + 'textbf{' + p(v[k][0]) + '}') if v[k][0] > .1 else p(v[k][0])} & {p(v[k][1])}" for k in ('gb', 'other', 'pb', 'wit')) + r' \\' + '\n'
w('loro', s + '\\hline\n\\end{tabular}\n')
# Monte Carlo
def mc(f): 
    g = defaultdict(lambda: defaultdict(list))
    for r in json.load(open(f)): g[r['rest'], r['fac']][r['stat'], r['rule'], r['kappa']].append(r)
    return g
s = r'\begin{tabular}{@{}llrrrrrrr@{}}' + '\n\\hline\n' + r'Task & Restorer & Uns. & \multicolumn{2}{c}{Reuse, BH} & \multicolumn{4}{c}{Withheld} \\' + '\n & & & $y_1$ & $y$ & none & BH & BY & e-BH ' + r'\\ \hline' + '\n'; worst = 0; bhmax = 0; semax = 0
for t in ('sr', 'deblur', 'denoise'):
    for (r, _), g in mc(f'out/mc_{t}_base.json').items():
        m = lambda k, q='fdp_t': np.mean([x[q] for x in g[k]]); se = lambda k: np.std([np.mean([x['fdp_t'] for x in g[k] if x['rep'] == i]) for i in range(50)]) / np.sqrt(50)
        s += f"{TN[t]} & {r} & {p(m(('T2', 'bh', 0.), 'bad_t'))} & {p(m(('T1', 'bh', 0.)))} & {p(m(('Tf', 'bh', 0.)))} & {p(m(('T2', 'none', 0.)), 2)} & {p(m(('T2', 'bh', 0.)), 2)} & {p(m(('T2', 'by', 0.)), 2)} & {p(m(('T2', 'ebh', 0.)), 2)}" + r' \\' + '\n'
        worst = max(worst, m(('T1', 'bh', 0.))); bhmax = max(bhmax, m(('T2', 'bh', 0.))); semax = max(semax, se(('T2', 'bh', 0.)))
w('mc', s + '\\hline\n\\end{tabular}\n'); M.update(naiveworst=f'{100 * worst:.0f}', mcbhmax=p(bhmax, 1), mcsemax=p(semax, 2))
# planted
s = r'\begin{tabular}{@{}llrrrrrr@{}}' + '\n\\hline\n' + r' & & \multicolumn{3}{c}{Planted} & \multicolumn{3}{c}{Genuine} \\' + '\nTask & Band & $n$ & Ref. & Cert. & $n$ & Cert. & Ref. ' + r'\\ \hline' + '\n'
for t, ds in (('sr', 'Set12'), ('deblur', 'Set12'), ('denoise', 'Set12'), ('mri', 'Brain')):
    P = [q for q in json.load(open(f'out/planted_{t}_{ds}.json')) if q['kappa'] == 0]
    for j, b in enumerate(('coarse', 'middle', 'fine')): r = [q for q in P if q['band'] == j]; S = lambda k: sum(q[k] for q in r); s += f"{TN[t] if j == 0 else ''} & {b} & {S('n')} & {p(S('ref') / max(S('n'), 1))} & {p(S('cert') / max(S('n'), 1))} & {S('ng')} & {p(S('gcert') / max(S('ng'), 1))} & {p(S('gref') / max(S('ng'), 1))}" + r' \\' + '\n'
w('planted', s + '\\hline\n\\end{tabular}\n')
# ablation
s = r'\begin{tabular}{@{}lrrrrrrrrr@{}}' + '\n\\hline\n & ' + ' & '.join(rf'\multicolumn{{3}}{{c}}{{{TN[t]}}}' for t in ('sr', 'deblur', 'denoise')) + r' \\' + '\nVariant' + ' & FDP & Pow. & Cov.' * 3 + r' \\ \hline' + '\n'; AB = {t: json.load(open(f'out/abl_{t}_Set12.json')) for t in ('sr', 'deblur', 'denoise')}
for v, ta, l in (('default', .5, r'default ($16\times16$, $\tau=1/2$)'), ('w8', .5, r'window $8\times8$'), ('w32', .5, r'window $32\times32$'), ('orient2', .5, '2 orientations'), ('orient4', .5, '4 orientations'), ('matched', .5, r'no inversion ($W=K^\top$)'), ('default', .25, r'$\tau=1/4$'), ('default', .75, r'$\tau=3/4$')):
    s += l
    for t in AB: r = [q for q in AB[t] if q['var'] == v and q['tau'] == ta and q['kappa'] == 0]; mm = lambda k: np.mean([q[k] for q in r]); s += f" & {p(mm('fdp_a'))} & {p(mm('pow_a'))} & {p(mm('cov'))}"
    s += r' \\' + '\n'
w('ablation', s + '\\hline\n\\end{tabular}\n')
# gating
s = r'\begin{tabular}{@{}lrrrrr@{}}' + '\n\\hline\n' + r'Restorer & PSNR & Ref. removed & Cert.\ only & Cert.\ only & Oracle \\' + '\n & & $\\kappa=0$ & $\\kappa=0$ & $\\kappa=\\kappa^\\ast$ & $a_b>\\frac12$ ' + r'\\ \hline' + '\n'
for t, ds in CF:
    g = json.load(open(f'out/gate_{t}_{ds}.json')); s += rf'\multicolumn{{6}}{{@{{}}l}}{{\textit{{{TN[t]}, {ds}}}}} \\' + '\n'
    for r in dict.fromkeys(q['rest'] for q in g): L = [q for q in g if q['rest'] == r]; m = lambda k: np.mean([q[k] for q in L]); s += f"{r} & {m('psnr'):.2f} & " + ' & '.join(f"{m(k) - m('psnr'):+.2f}".replace('-', '$-$').replace('+', '$+$') for k in ('ref', 'cert0', 'certk', 'oracle')) + r' \\' + '\n'
w('gate', s + '\\hline\n\\end{tabular}\n')
# kappa on calibration set
s = r'\begin{tabular}{@{}l' + 'r' * len(K['grid']) + '@{}}\n\\hline\n$\\kappa$ & ' + ' & '.join(f'{k:g}' for k in K['grid']) + r' \\ \hline' + '\n' + ''.join(TN[t] + ' & ' + ' & '.join((rf'\textbf{{{p(v)}}}' if k == KS[t] else p(v)) for k, v in zip(K['grid'], K['worst'][t])) + r' \\' + '\n' for t in K['fdp']) + '\\hline\n\\end{tabular}\n'; w('kappa', s)
# robustness (kernel, Poisson)
s = r'\begin{tabular}{@{}llrrrrr@{}}' + '\n\\hline\nSetting & Restorer & Uns. & BH & BY & e-BH & Pow.\\ (BH) ' + r'\\ \hline' + '\n'
for f, l in (('denoise_poisson', 'Poisson, denoising'), ('deblur_poisson', 'Poisson, deblurring'), ('deblur_kernel', 'Kernel error')):
    for (r, _), g in mc(f'out/mc_{f}.json').items(): m = lambda k, q='fdp_t': np.mean([x[q] for x in g[k]]); s += f"{l} & {r} & {p(m(('T2', 'bh', 0.), 'bad_t'))} & {p(m(('T2', 'bh', 0.)), 2)} & {p(m(('T2', 'by', 0.)), 2)} & {p(m(('T2', 'ebh', 0.)), 2)} & {p(m(('T2', 'bh', 0.), 'pow_a'))}" + r' \\' + '\n'
w('robust', s + '\\hline\n\\end{tabular}\n')
M.update({'kstar' + t: f'{KS[t]:g}' for t in KS}); M['nrest'] = str(len({r for A in ALL.values() for r in A['d']['rests']})); M['nclaims'] = f"{sum(np.sum(A['d']['rms'] >= 1 / 255) for A in ALL.values()):,}".replace(',', '\\,'); M['nimg'] = str(sum(len(A['d']['rests']) * int(A['d']['img'].max() + 1) for A in ALL.values()))
for t, k, R in (('sr', 'lossSR', ('Wiener', 'SwinIR', 'BSRGAN')), ('deblur', 'lossDB', ('Wiener', 'TV', 'PnP-IRCNN')), ('denoise', 'lossDN', ('TV', 'BM3D', 'IRCNN'))):
    P0 = {(m['img'], m['rest']): m['psnr'] for m in json.load(open(f'out/{t}_Set12_a0.json'))}; M[k] = f"{np.mean([P0[m['img'], m['rest']] - m['psnr'] for m in json.load(open(f'out/{t}_Set12.json')) if m['rest'] in R]):.2f}"
if os.path.exists('out/timing.json'): M['auditsec'] = json.load(open('out/timing.json'))['audit']
open(os.path.join(O, '..', 'numbers.tex'), 'w').write(''.join(rf'\newcommand{{\{k}}}{{{v}}}' + '\n' for k, v in M.items() if v)); print(M)
