"""Choose the leakage constant on BSD-cal: the smallest grid value whose mean image-level FDP is at most q for every restorer; one value per operator."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from witness import evaluate as E
G = [0, .25, .5, .75, 1, 1.25, 1.5, 2, 2.5, 3]; D = {t: E.load(f'out/{t}_BSD-cal') for t in ('sr', 'deblur', 'denoise', 'mri')}
T, W = {}, {}
for t, d in D.items():
    S = [E.sweep(d, kappa=k) for k in G]; T[t] = [E.mean(s, 'fdp_a') for s in S]
    W[t] = [max(E.mean([r for r in s if r['rest'] == i], 'fdp_a') for i in range(len(d['rests']))) for s in S]
ks = {t: next((k for i, k in enumerate(G) if W[t][i] <= .1), G[-1]) for t in W}
json.dump(dict(grid=G, fdp=T, worst=W, kstar=ks), open('out/kappa.json', 'w'), indent=1); print(T, W, ks, sep='\n')
