# -*- coding: utf-8 -*-
"""EN sekiller: Figure 1 (CD diagram), Figure 3 (lambda sweep), Figure 4 (ablation).
Figure 2 ve Figure 5 EN surumleri zaten var (fig_outlier.py, fig_rr_scatter.py)."""
import numpy as np, pandas as pd, io, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, spearmanr
import scikit_posthocs as sph
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from cohwes_core import cohwes_scores, ranks_from_scores, lambda_adaptive

df = pd.read_csv('results_montecarlo.csv')
ov = df[df.outlier > 0]

# ---------- Figure 1 EN: CD diyagrami ----------
piv = ov.pivot_table(index=['m','n','dist','scheme','outlier'], columns='method', values='out_spear').dropna()
ranks = piv.rank(axis=1, ascending=False)
avg_rank = ranks.mean().sort_values()
nem = sph.posthoc_nemenyi_friedman(piv.values)
nem.index = piv.columns; nem.columns = piv.columns
plt.figure(figsize=(9, 2.6))
sph.critical_difference_diagram(avg_rank, nem)
plt.title('Critical Difference (CD) diagram — outlier robustness')
plt.tight_layout(); plt.savefig('figures/sekil_cd_outlier_EN.png', dpi=150); plt.close()
print('Figure 1 EN uretildi (cd_outlier_EN)')

# ---------- Figure 4 EN: ablation ----------
fig, ax = plt.subplots(figsize=(6, 4))
abl = ['COHWES-1', 'COHWES-A', 'COHWES-05', 'COHWES-0']
pr2 = ov.pivot_table(index='outlier', columns='method', values='out_spear')[abl]
pr2.index = [f'{int(x*100)}%' for x in pr2.index]
pr2.plot(kind='bar', ax=ax)
ax.set_ylabel('Mean Spearman (post-outlier)'); ax.set_xlabel('Outlier ratio')
ax.set_title('Ablation: λ extremes vs. the adaptive variant'); ax.legend(fontsize=8)
plt.setp(ax.get_xticklabels(), rotation=0)
fig.tight_layout(); fig.savefig('figures/sekil_ablation_EN.png', dpi=150); plt.close()
print('Figure 4 EN uretildi (ablation_EN)')

# ---------- Figure 3 EN: lambda sweep (deney47 Deney 4 birebir, seed=2024) ----------
rng = np.random.default_rng(2024)
def gen(m, n, dist, rng):
    if dist == 'uniform': return rng.uniform(1, 100, (m, n))
    if dist == 'lognormal': return rng.lognormal(3, .5, (m, n))
    if dist == 'beta': return rng.beta(2, 5, (m, n))*100 + 1
    return np.clip(rng.normal(50, 15, (m, n)), 1, None)
def inject(X, ratio, rng):
    Xo = X.copy(); m, n = X.shape
    for _ in range(int(ratio*m*n)):
        i = rng.integers(0, m); j = rng.integers(0, n); Xo[i, j] = X[:, j].mean() + 5*X[:, j].std()
    return Xo
def spc(a, b):
    r = spearmanr(a, b).statistic; return 1.0 if np.isnan(r) else r

LAMS = np.round(np.arange(0, 1.01, 0.1), 1)
N = 1500; out_rob = {l: 0.0 for l in LAMS}; fidelity = {l: 0.0 for l in LAMS}
A_rob = A_fid = A_lam = 0.0
for _ in range(N):
    m = int(rng.choice([10, 25])); n = int(rng.choice([4, 5])); dist = rng.choice(['uniform','normal','lognormal','beta'])
    X = gen(m, n, dist, rng); types = rng.choice([1, -1], n); types[0] = 1; types[-1] = -1; w = rng.dirichlet(np.ones(n))
    Xo = inject(X, 0.10, rng)
    rank_card = ranks_from_scores(cohwes_scores(X, w, types, 1.0), True)
    for l in LAMS:
        rc = ranks_from_scores(cohwes_scores(X, w, types, l), True)
        ro = ranks_from_scores(cohwes_scores(Xo, w, types, l), True)
        out_rob[l] += spc(rc, ro)
        fidelity[l] += spc(rc, rank_card)
    la = lambda_adaptive(X); ra = ranks_from_scores(cohwes_scores(X, w, types, la), True)
    rao = ranks_from_scores(cohwes_scores(Xo, w, types, la), True)
    A_rob += spc(ra, rao); A_fid += spc(ra, rank_card); A_lam += la.mean()
for d in (out_rob, fidelity):
    for l in LAMS: d[l] /= N
A_rob /= N; A_fid /= N; A_lam /= N

fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.plot(LAMS, [out_rob[l] for l in LAMS], 'o-', label='Outlier robustness', color='tab:red')
ax.plot(LAMS, [fidelity[l] for l in LAMS], 's-', label='Magnitude fidelity (closeness to cardinal)', color='tab:blue')
ax.scatter([A_lam], [A_rob], color='tab:red', s=90, zorder=5, edgecolor='k')
ax.scatter([A_lam], [A_fid], color='tab:blue', s=90, zorder=5, edgecolor='k')
ax.annotate('COHWES-A', (A_lam, A_rob), textcoords='offset points', xytext=(6, -12), fontsize=9)
ax.set_xlabel('λ (cardinal weight)'); ax.set_ylabel('Mean Spearman')
ax.set_title('λ sweep: the robustness–magnitude trade-off'); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig('figures/sekil_lambda_sweep_EN.png', dpi=150); plt.close()
print(f'Figure 3 EN uretildi (lambda_sweep_EN)  [dogrulama: rob {out_rob[0.0]:.3f}->{out_rob[1.0]:.3f}, fid {fidelity[1.0]:.3f}->{fidelity[0.0]:.3f}, A: lam={A_lam:.2f} rob={A_rob:.3f} fid={A_fid:.3f}]')
