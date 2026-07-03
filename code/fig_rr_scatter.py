# -*- coding: utf-8 -*-
"""Sekil 5 - Sira tersliginin iki boyutu: siklik (x) vs ortalama goreli sira korelasyonu (y).
COHWES-F yapisal olarak (0, 1) noktasindadir (SPOTIS ile cakisir). TR + EN."""
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('results_montecarlo.csv')
g = df.groupby('method').agg(freq=('rr_any', 'mean'),
                             add=('rr_add_spear', 'mean'),
                             rem=('rr_rem_spear', 'mean'))
g['corr'] = (g['add'] + g['rem']) / 2

METHODS = ['COHWES-A', 'SAW', 'TOPSIS', 'VIKOR', 'COPRAS', 'MARCOS',
           'CoCoSo', 'DNMA', 'Borda', 'SPOTIS']

# etiket kaydirmalari (puan cinsinden) — cakismayi onlemek icin elle
OFF = {'COHWES-A': (-82, 10), 'SAW': (-6, 10), 'TOPSIS': (8, 6), 'VIKOR': (8, -12),
       'COPRAS': (-52, -14), 'MARCOS': (8, -4), 'CoCoSo': (8, 6),
       'DNMA': (6, -14), 'Borda': (5, 8), 'SPOTIS': (0, 0)}

LANG = {
    'TR': dict(title='Sıra tersliğinin iki boyutu: sıklık ve derece',
               xlabel='Terslik sıklığı (ekleme veya çıkarma sonrası)',
               ylabel='Ortalama göreli sıra korelasyonu',
               joint='COHWES-F ve SPOTIS\n(tam bağışıklık)',
               ideal='ideal bölge',
               out='figures/sekil_rr_scatter.png'),
    'EN': dict(title='Two dimensions of rank reversal: frequency and degree',
               xlabel='Reversal frequency (after addition or removal)',
               ylabel='Mean relative rank correlation',
               joint='COHWES-F and SPOTIS\n(full immunity)',
               ideal='ideal region',
               out='figures/sekil_rr_scatter_EN.png'),
}

for lang, L in LANG.items():
    fig, ax = plt.subplots(figsize=(8.2, 5.4), dpi=200)
    for meth in METHODS:
        if meth == 'SPOTIS':
            continue                       # (0,1) noktasi COHWES-F ile birlikte cizilecek
        x, y = g.loc[meth, 'freq'], g.loc[meth, 'corr']
        if meth == 'COHWES-A':
            ax.scatter(x, y, s=130, color='#ff7f0e', zorder=5, edgecolor='k', lw=0.8)
            ax.annotate('COHWES-A', (x, y), textcoords='offset points',
                        xytext=OFF[meth], fontsize=10, fontweight='bold', color='#ff7f0e')
        else:
            ax.scatter(x, y, s=60, color='#4477aa', zorder=3, alpha=0.85)
            ax.annotate(meth, (x, y), textcoords='offset points',
                        xytext=OFF[meth], fontsize=9)
    # COHWES-F + SPOTIS ortak noktasi (0, 1): F yildiz, SPOTIS halka
    ax.scatter([0], [1], s=340, facecolors='none', edgecolors='#8c564b',
               lw=1.6, zorder=4)
    ax.scatter([0], [1], s=180, marker='*', color='#ff7f0e',
               edgecolor='k', lw=0.6, zorder=6)
    ax.annotate(L['joint'], (0, 1), textcoords='offset points', xytext=(16, -28),
                fontsize=10, fontweight='bold')
    # ideal bolge notu (sol ust, ok olmadan)
    ax.text(0.012, 1.0018, L['ideal'], fontsize=9, style='italic', color='0.35')
    ax.set_title(L['title'], fontsize=13, pad=12)
    ax.set_xlabel(L['xlabel'], fontsize=11)
    ax.set_ylabel(L['ylabel'], fontsize=11)
    ax.set_xlim(-0.05, 1.0)
    ax.set_ylim(0.974, 1.004)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(L['out'], bbox_inches='tight')
    plt.close(fig)
    print('Uretildi:', L['out'])

print(g.loc[METHODS, ['freq', 'corr']].round(4))
