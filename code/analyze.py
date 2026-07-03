# -*- coding: utf-8 -*-
"""İstatistiksel testler (Friedman/Nemenyi) + sekiller."""
import pandas as pd, numpy as np, io, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, wilcoxon
import scikit_posthocs as sp
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

df = pd.read_csv('results_montecarlo.csv')
METHODS = sorted(df.method.unique())

def friedman_block(metric, subset, higher_better=True):
    """Bloklar=hucreler, islemler=yontemler. Doner: avg_rank serisi, friedman p, nemenyi matris."""
    piv = subset.pivot_table(index=['m','n','dist','scheme','outlier'], columns='method', values=metric)
    piv = piv.dropna()
    # her blokta yontemleri sirala (1=en iyi)
    ranks = piv.rank(axis=1, ascending=not higher_better)
    avg_rank = ranks.mean().sort_values()
    stat, p = friedmanchisquare(*[piv[m].values for m in piv.columns])
    nem = sp.posthoc_nemenyi_friedman(piv.values)
    nem.index = piv.columns; nem.columns = piv.columns
    return avg_rank, p, nem, piv

# --- Aykiri robustlugu (out_spear) ---
ov = df[df.outlier > 0]
ar, p, nem, piv = friedman_block('out_spear', ov, higher_better=True)
print('=== FRIEDMAN: aykiri robustlugu (out_spear, outlier>0) ===')
print(f'Friedman p = {p:.3e}  (bloklar={len(piv)}, yontem={len(ar)})')
print('Ortalama sira (dusuk=daha robust):')
print(ar.round(2).to_string())
print()
print('COHWES-A, Nemenyi ile su yontemlerden ANLAMLI farkli (p<0.05):')
ca = nem['COHWES-A']
better = [m for m in METHODS if m!='COHWES-A' and ca[m]<0.05 and ar['COHWES-A']<ar[m]]
worse  = [m for m in METHODS if m!='COHWES-A' and ca[m]<0.05 and ar['COHWES-A']>ar[m]]
print('  DAHA ROBUST (anlamli):', better)
print('  daha az robust (anlamli):', worse)
print()

# Wilcoxon: COHWES-A vs her yontem (out_spear, hucre ortalamalari)
print('=== WILCOXON: COHWES-A vs benchmark (out_spear, outlier>0) ===')
for m in ['SAW','TOPSIS','VIKOR','COPRAS','MARCOS','CoCoSo','DNMA','SPOTIS','Borda']:
    a = piv['COHWES-A'].values; b = piv[m].values
    try:
        st, pw = wilcoxon(a, b)
        sign = '+' if a.mean()>b.mean() else '-'
        print(f'  COHWES-A vs {m:7}: dif={a.mean()-b.mean():+.4f} ({sign}) p={pw:.2e}')
    except Exception as e:
        print(f'  {m}: {e}')

# --- SEKILLER ---
# Sekil 1: aykiri orana gore out_spear (secili yontemler)
fig, ax = plt.subplots(figsize=(7,4.5))
sel = ['Borda','COHWES-A','COHWES-1','SAW','TOPSIS','SPOTIS','DNMA']
pr = ov.pivot_table(index='outlier', columns='method', values='out_spear')
for m in sel:
    ax.plot(pr.index*100, pr[m], marker='o', label=m, linewidth=2 if m=='COHWES-A' else 1)
ax.set_xlabel('Aykırı değer oranı (%)'); ax.set_ylabel('Ortalama Spearman (aykırı sonrası)')
ax.set_title('Aykırı değer robustluğu'); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig('figures/sekil_outlier_robustluk.png', dpi=150); plt.close()

# Sekil 2: CD diyagrami (out_spear)
plt.figure(figsize=(9,2.6))
sp.critical_difference_diagram(ar, nem)
plt.title('Kritik Fark (CD) diyagramı — aykırı robustluğu (out_spear)')
plt.tight_layout(); plt.savefig('figures/sekil_cd_outlier.png', dpi=150); plt.close()

# Sekil 3: ablation (out_spear, aykiri orana gore)
fig, ax = plt.subplots(figsize=(6,4))
abl = ['COHWES-1','COHWES-A','COHWES-05','COHWES-0']
pr2 = ov.pivot_table(index='outlier', columns='method', values='out_spear')[abl]
pr2.index = [f'%{int(x*100)}' for x in pr2.index]
pr2.plot(kind='bar', ax=ax); ax.set_ylabel('out_spear'); ax.set_xlabel('Aykırı oran')
ax.set_title('Bileşen çıkarma (ablasyon): λ uçları vs uyarlanır'); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig('figures/sekil_ablation.png', dpi=150); plt.close()

print('\nSekiller kaydedildi: figures/ (outlier_robustluk, cd_outlier, ablation)')
