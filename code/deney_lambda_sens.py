# -*- coding: utf-8 -*-
"""Hakem duzeltmesi (Major 4.2):
(A) lambda hiper-parametre duyarliligi: fonksiyonel form {1/tau, exp(1-tau)} x sinirlar {(.1,.9),(.2,.8),(.3,.7)}
(B) lambda_j dagilimi: simulasyon evreninde lambda'larin ne kadari sinirlarda, ne kadari arada?
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from scipy.stats import spearmanr
from cohwes_core import cohwes_scores, ranks_from_scores

rng = np.random.default_rng(777)

def gen(m, n, dist, rng):
    if dist == 'uniform': return rng.uniform(1, 100, (m, n))
    if dist == 'lognormal': return rng.lognormal(3, .5, (m, n))
    if dist == 'beta': return rng.beta(2, 5, (m, n))*100 + 1
    return np.clip(rng.normal(50, 15, (m, n)), 1, None)

def inject(X, ratio, rng):
    Xo = X.copy(); m, n = X.shape
    for _ in range(int(ratio*m*n)):
        i = rng.integers(0, m); j = rng.integers(0, n)
        Xo[i, j] = X[:, j].mean() + 5*X[:, j].std()
    return Xo

def spc(a, b):
    r = spearmanr(a, b).statistic
    return 1.0 if np.isnan(r) else r

def lam_config(X, form, lo, hi):
    X = np.asarray(X, float); n = X.shape[1]; lam = np.zeros(n)
    for j in range(n):
        col = X[:, j]; s = col.std(ddof=0)
        med = np.median(col); mad = np.median(np.abs(col - med))
        if s == 0: lam[j] = hi
        elif mad == 0: lam[j] = lo
        else:
            tau = s / (1.4826 * mad)
            g = 1.0/tau if form == 'inv' else np.exp(1.0 - tau)
            lam[j] = min(hi, max(lo, g))
    return lam

# ---------- (A) duyarlilik ----------
CONFIGS = [(f, lo, hi) for f in ('inv', 'exp') for lo, hi in ((0.1, 0.9), (0.2, 0.8), (0.3, 0.7))]
N = 800
acc = {c: [0.0, 0.0, 0.0] for c in CONFIGS}   # robustluk, sadakat, ort lambda
for _ in range(N):
    m = int(rng.choice([10, 25])); n = int(rng.choice([4, 5]))
    dist = rng.choice(['uniform', 'normal', 'lognormal', 'beta'])
    X = gen(m, n, dist, rng)
    types = rng.choice([1, -1], n); types[0] = 1; types[-1] = -1
    w = rng.dirichlet(np.ones(n))
    Xo = inject(X, 0.10, rng)
    rank_card = ranks_from_scores(cohwes_scores(X, w, types, 1.0), True)
    for c in CONFIGS:
        lam = lam_config(X, *c)
        rc = ranks_from_scores(cohwes_scores(X, w, types, lam), True)
        ro = ranks_from_scores(cohwes_scores(Xo, w, types, lam), True)
        acc[c][0] += spc(rc, ro); acc[c][1] += spc(rc, rank_card); acc[c][2] += lam.mean()

print('=== (A) Hiper-parametre duyarliligi (N=%d, %%10 aykiri) ===' % N)
print(f'{"form":6}{"(lo,hi)":12}{"robustluk":>11}{"sadakat":>10}{"ort.lam":>9}')
for c in CONFIGS:
    r, f, l = [v/N for v in acc[c]]
    print(f'{c[0]:6}({c[1]},{c[2]})   {r:>11.3f}{f:>10.3f}{l:>9.2f}')

# ---------- (B) lambda dagilimi ----------
LO, HI = 0.2, 0.8
tot = at_lo = at_hi = 0
by_dist = {}
for dist in ['uniform', 'normal', 'lognormal', 'beta']:
    dl = dh = dt = 0
    for m in [5, 10, 25, 50, 100]:
        for _ in range(100):
            X = gen(m, 5, dist, rng)
            lam = lam_config(X, 'inv', LO, HI)
            dl += int(np.sum(lam <= LO + 1e-12)); dh += int(np.sum(lam >= HI - 1e-12)); dt += len(lam)
    by_dist[dist] = (dl/dt, dh/dt, 1 - dl/dt - dh/dt)
    at_lo += dl; at_hi += dh; tot += dt
print('\n=== (B) lambda_j dagilimi (sinir 0.2/0.8, n=5, %0 aykiri temel veri) ===')
print(f'{"dagilim":10}{"alt sinirda":>12}{"ust sinirda":>12}{"arada":>8}')
for d, (a, b, c) in by_dist.items():
    print(f'{d:10}{100*a:>11.1f}%{100*b:>11.1f}%{100*c:>7.1f}%')
print(f'{"TOPLAM":10}{100*at_lo/tot:>11.1f}%{100*at_hi/tot:>11.1f}%{100*(1-at_lo/tot-at_hi/tot):>7.1f}%')
