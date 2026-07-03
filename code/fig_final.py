# -*- coding: utf-8 -*-
"""FINAL sekiller (TR+EN, 5'er adet): gorsel-ici basliklar KALDIRILDI (dergi kurali),
SAW-P eklendi (Sekil 1 CD, Sekil 2 aykiri-oran, Sekil 5 scatter). Birlesik CSV kullanilir."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, io, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from scipy.stats import spearmanr
import scikit_posthocs as sph
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from cohwes_core import cohwes_scores, ranks_from_scores, lambda_adaptive

df = pd.concat([pd.read_csv('results_montecarlo.csv'), pd.read_csv('results_sawp.csv')], ignore_index=True)
ov = df[df.outlier > 0]

# ---------------- Sekil 1: CD diyagrami (TR + EN ayni icerik, basliksiz) ----------------
piv = ov.pivot_table(index=['m','n','dist','scheme','outlier'], columns='method', values='out_spear').dropna()
ar = piv.rank(axis=1, ascending=False).mean().sort_values()
nem = sph.posthoc_nemenyi_friedman(piv.values); nem.index = piv.columns; nem.columns = piv.columns
for out in ['figures/sekil_cd_outlier.png', 'figures/sekil_cd_outlier_EN.png']:
    plt.figure(figsize=(9, 2.8))
    sph.critical_difference_diagram(ar, nem)
    plt.tight_layout(); plt.savefig(out, dpi=150); plt.close()
print('Sekil 1 TR+EN uretildi (14 yontem, basliksiz)')

# ---------------- Sekil 2: aykiri oran (TR + EN, SAW-P eklendi, basliksiz) ----------------
pv = df.pivot_table(index='outlier', columns='method', values='out_spear', aggfunc='mean')
x = [0, 5, 10]
def ser(m): return [pv.loc[0.0, m], pv.loc[0.05, m], pv.loc[0.10, m]]
named = {'SAW': '#d62728', 'TOPSIS': '#9467bd', 'SPOTIS': '#8c564b', 'SAW-P': '#17becf'}
others = ['VIKOR', 'COPRAS', 'MARCOS', 'CoCoSo', 'DNMA']
L2 = {'TR': dict(xlabel='Aykırı değer oranı (%)', ylabel='Ortalama Spearman korelasyonu (aykırı değer sonrası)',
                 borda='Borda (saf ordinal)', others='Diğer kardinal yöntemler', out='figures/sekil_outlier_robustluk.png'),
      'EN': dict(xlabel='Outlier ratio (%)', ylabel='Mean Spearman correlation (post-outlier)',
                 borda='Borda (pure ordinal)', others='Other cardinal methods', out='figures/sekil_outlier_robustluk_EN.png')}
for lang, L in L2.items():
    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=200)
    for i, m in enumerate(others):
        ax.plot(x, ser(m), color='0.7', lw=1.0, zorder=1, label=L['others'] if i == 0 else None)
    for m, c in named.items():
        ax.plot(x, ser(m), color=c, lw=1.6, marker='o', ms=4, zorder=3, label=m)
    ax.plot(x, ser('Borda'), color='#2ca02c', lw=1.8, ls='--', marker='s', ms=4, zorder=3, label=L['borda'])
    ax.plot(x, ser('COHWES-A'), color='#ff7f0e', lw=3.2, marker='o', ms=8, zorder=5, label='COHWES-A')
    ax.set_xlabel(L['xlabel'], fontsize=11); ax.set_ylabel(L['ylabel'], fontsize=11)
    ax.set_xticks(x); ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.grid(True, which='major', alpha=0.35); ax.set_ylim(0.50, 1.02)
    h, l = ax.get_legend_handles_labels()
    order = [l.index('COHWES-A'), l.index(L['borda'])] + [l.index(m) for m in named] + [l.index(L['others'])]
    ax.legend([h[i] for i in order], [l[i] for i in order], fontsize=9, loc='lower left', framealpha=0.95)
    fig.tight_layout(); fig.savefig(L['out'], bbox_inches='tight'); plt.close(fig)
print('Sekil 2 TR+EN uretildi (SAW-P eklendi, basliksiz)')

# ---------------- Sekil 4: ablasyon (TR + EN, basliksiz) ----------------
abl = ['COHWES-1', 'COHWES-A', 'COHWES-05', 'COHWES-0']
pr2 = ov.pivot_table(index='outlier', columns='method', values='out_spear')[abl]
L4 = {'TR': dict(y='Ortalama Spearman (aykırı sonrası)', x='Aykırı oran', fmt='%{v}', out='figures/sekil_ablation.png'),
      'EN': dict(y='Mean Spearman (post-outlier)', x='Outlier ratio', fmt='{v}%', out='figures/sekil_ablation_EN.png')}
for lang, L in L4.items():
    p2 = pr2.copy()
    p2.index = [L['fmt'].replace('{v}', str(int(v*100))) for v in p2.index]
    fig, ax = plt.subplots(figsize=(6, 4))
    p2.plot(kind='bar', ax=ax); ax.set_ylabel(L['y']); ax.set_xlabel(L['x']); ax.legend(fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=0)
    fig.tight_layout(); fig.savefig(L['out'], dpi=150); plt.close(fig)
print('Sekil 4 TR+EN uretildi (basliksiz)')

# ---------------- Sekil 5: scatter (TR + EN, SAW-P eklendi, basliksiz) ----------------
g = df.groupby('method').agg(freq=('rr_any','mean'), add=('rr_add_spear','mean'), rem=('rr_rem_spear','mean'))
g['corr'] = (g['add'] + g['rem'])/2
METHODS = ['COHWES-A','SAW','SAW-P','TOPSIS','VIKOR','COPRAS','MARCOS','CoCoSo','DNMA','Borda']
OFF = {'COHWES-A': (-82,10), 'SAW': (-6,10), 'SAW-P': (8,-4), 'TOPSIS': (8,6), 'VIKOR': (8,-12),
       'COPRAS': (-52,-14), 'MARCOS': (8,-14), 'CoCoSo': (8,6), 'DNMA': (6,-14), 'Borda': (5,8)}
L5 = {'TR': dict(xlabel='Terslik sıklığı (ekleme veya çıkarma sonrası)', ylabel='Ortalama göreli sıra korelasyonu',
                 joint='COHWES-F ve SPOTIS\n(tam bağışıklık)', ideal='ideal bölge', out='figures/sekil_rr_scatter.png'),
      'EN': dict(xlabel='Reversal frequency (after addition or removal)', ylabel='Mean relative rank correlation',
                 joint='COHWES-F and SPOTIS\n(full immunity)', ideal='ideal region', out='figures/sekil_rr_scatter_EN.png')}
for lang, L in L5.items():
    fig, ax = plt.subplots(figsize=(8.2, 5.4), dpi=200)
    for meth in METHODS:
        xv, yv = g.loc[meth,'freq'], g.loc[meth,'corr']
        if meth == 'COHWES-A':
            ax.scatter(xv, yv, s=130, color='#ff7f0e', zorder=5, edgecolor='k', lw=0.8)
            ax.annotate('COHWES-A', (xv,yv), textcoords='offset points', xytext=OFF[meth],
                        fontsize=10, fontweight='bold', color='#ff7f0e')
        else:
            c = '#17becf' if meth=='SAW-P' else '#4477aa'
            ax.scatter(xv, yv, s=60, color=c, zorder=3, alpha=0.9)
            ax.annotate(meth, (xv,yv), textcoords='offset points', xytext=OFF[meth], fontsize=9)
    ax.scatter([0],[1], s=340, facecolors='none', edgecolors='#8c564b', lw=1.6, zorder=4)
    ax.scatter([0],[1], s=180, marker='*', color='#ff7f0e', edgecolor='k', lw=0.6, zorder=6)
    ax.annotate(L['joint'], (0,1), textcoords='offset points', xytext=(16,-28), fontsize=10, fontweight='bold')
    ax.text(0.012, 1.0018, L['ideal'], fontsize=9, style='italic', color='0.35')
    ax.set_xlabel(L['xlabel'], fontsize=11); ax.set_ylabel(L['ylabel'], fontsize=11)
    ax.set_xlim(-0.05, 1.0); ax.set_ylim(0.974, 1.004); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(L['out'], bbox_inches='tight'); plt.close(fig)
print('Sekil 5 TR+EN uretildi (SAW-P eklendi, basliksiz)')

# ---------------- Sekil 3: lambda sweep (TR + EN, seed=2024 birebir, basliksiz) ----------------
rng = np.random.default_rng(2024)
def gen(m,n,dist,rng):
    if dist=='uniform': return rng.uniform(1,100,(m,n))
    if dist=='lognormal': return rng.lognormal(3,.5,(m,n))
    if dist=='beta': return rng.beta(2,5,(m,n))*100+1
    return np.clip(rng.normal(50,15,(m,n)),1,None)
def inject(X,ratio,rng):
    Xo=X.copy(); m,n=X.shape
    for _ in range(int(ratio*m*n)):
        i=rng.integers(0,m); j=rng.integers(0,n); Xo[i,j]=X[:,j].mean()+5*X[:,j].std()
    return Xo
def spc(a,b):
    r=spearmanr(a,b).statistic; return 1.0 if np.isnan(r) else r
LAMS=np.round(np.arange(0,1.01,0.1),1); N=1500
out_rob={l:0.0 for l in LAMS}; fidelity={l:0.0 for l in LAMS}; A_rob=A_fid=A_lam=0.0
for _ in range(N):
    m=int(rng.choice([10,25])); n=int(rng.choice([4,5])); dist=rng.choice(['uniform','normal','lognormal','beta'])
    X=gen(m,n,dist,rng); types=rng.choice([1,-1],n); types[0]=1; types[-1]=-1; w=rng.dirichlet(np.ones(n))
    Xo=inject(X,0.10,rng)
    rank_card=ranks_from_scores(cohwes_scores(X,w,types,1.0),True)
    for l in LAMS:
        rc=ranks_from_scores(cohwes_scores(X,w,types,l),True)
        ro=ranks_from_scores(cohwes_scores(Xo,w,types,l),True)
        out_rob[l]+=spc(rc,ro); fidelity[l]+=spc(rc,rank_card)
    la=lambda_adaptive(X); ra=ranks_from_scores(cohwes_scores(X,w,types,la),True)
    rao=ranks_from_scores(cohwes_scores(Xo,w,types,la),True)
    A_rob+=spc(ra,rao); A_fid+=spc(ra,rank_card); A_lam+=la.mean()
for d in (out_rob,fidelity):
    for l in LAMS: d[l]/=N
A_rob/=N; A_fid/=N; A_lam/=N
L3 = {'TR': dict(r='Aykırı-değer robustluğu', f='Büyüklük sadakati (kardinale yakınlık)',
                 x='λ (kardinal ağırlık)', y='Ortalama Spearman', out='figures/sekil_lambda_sweep.png'),
      'EN': dict(r='Outlier robustness', f='Magnitude fidelity (closeness to cardinal)',
                 x='λ (cardinal weight)', y='Mean Spearman', out='figures/sekil_lambda_sweep_EN.png')}
for lang, L in L3.items():
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(LAMS,[out_rob[l] for l in LAMS],'o-',label=L['r'],color='tab:red')
    ax.plot(LAMS,[fidelity[l] for l in LAMS],'s-',label=L['f'],color='tab:blue')
    ax.scatter([A_lam],[A_rob],color='tab:red',s=90,zorder=5,edgecolor='k')
    ax.scatter([A_lam],[A_fid],color='tab:blue',s=90,zorder=5,edgecolor='k')
    ax.annotate('COHWES-A',(A_lam,A_rob),textcoords='offset points',xytext=(6,-12),fontsize=9)
    ax.set_xlabel(L['x']); ax.set_ylabel(L['y']); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(L['out'],dpi=150); plt.close(fig)
print('Sekil 3 TR+EN uretildi (basliksiz)')
print('TAMAM: 10 sekil dosyasi guncellendi')
