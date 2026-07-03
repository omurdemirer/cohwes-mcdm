# -*- coding: utf-8 -*-
"""Sekil 2 - Aykiri deger oraninin robustluga etkisi (TR + EN)."""
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

df = pd.read_csv('results_montecarlo.csv')
piv = df.pivot_table(index='method', columns='outlier', values='out_spear', aggfunc='mean')
x = [0, 5, 10]
def series(m):
    return [piv.loc[m, 0.0], piv.loc[m, 0.05], piv.loc[m, 0.10]]

named = {'SAW': '#d62728', 'TOPSIS': '#9467bd', 'SPOTIS': '#8c564b'}
others = ['VIKOR', 'COPRAS', 'MARCOS', 'CoCoSo', 'DNMA']

LANG = {
    'TR': dict(
        title='Aykırı değer oranının sıralama robustluğuna etkisi',
        xlabel='Aykırı değer oranı (%)',
        ylabel='Ortalama Spearman korelasyonu (aykırı değer sonrası)',
        borda='Borda (saf ordinal)', others='Diğer kardinal yöntemler',
        out='figures/sekil_outlier_robustluk.png'),
    'EN': dict(
        title='Effect of outlier ratio on ranking robustness',
        xlabel='Outlier ratio (%)',
        ylabel='Mean Spearman correlation (post-outlier)',
        borda='Borda (pure ordinal)', others='Other cardinal methods',
        out='figures/sekil_outlier_robustluk_EN.png'),
}

for lang, L in LANG.items():
    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=200)
    # diger kardinaller - ince gri
    for i, m in enumerate(others):
        ax.plot(x, series(m), color='0.7', lw=1.0, zorder=1,
                label=L['others'] if i == 0 else None)
    # isimli kardinaller
    for m, c in named.items():
        ax.plot(x, series(m), color=c, lw=1.6, marker='o', ms=4, zorder=3, label=m)
    # Borda - saf ordinal tavan (kesikli)
    ax.plot(x, series('Borda'), color='#2ca02c', lw=1.8, ls='--',
            marker='s', ms=4, zorder=3, label=L['borda'])
    # COHWES-A - kahraman
    ax.plot(x, series('COHWES-A'), color='#ff7f0e', lw=3.2, marker='o', ms=8,
            zorder=5, label='COHWES-A')

    ax.set_title(L['title'], fontsize=13, pad=12)
    ax.set_xlabel(L['xlabel'], fontsize=11)
    ax.set_ylabel(L['ylabel'], fontsize=11)
    ax.set_xticks(x)
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.grid(True, which='major', alpha=0.35)
    ax.set_ylim(0.50, 1.02)
    # legend sirasi: COHWES-A once
    h, l = ax.get_legend_handles_labels()
    order = [l.index('COHWES-A'), l.index(L['borda'])] + \
            [l.index(m) for m in named] + [l.index(L['others'])]
    ax.legend([h[i] for i in order], [l[i] for i in order],
              fontsize=9, loc='lower left', framealpha=0.95, ncol=1)
    fig.tight_layout()
    fig.savefig(L['out'], bbox_inches='tight')
    plt.close(fig)
    print('Uretildi:', L['out'])
