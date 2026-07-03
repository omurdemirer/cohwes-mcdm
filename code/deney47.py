# -*- coding: utf-8 -*-
"""Deney 4: lambda taramasi (aykiri-robustluk vs buyukluk-sadakati odunlesimi).
   Deney 7: olcek degismezligi."""
import numpy as np, io, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8')
from cohwes_core import cohwes_scores, ranks_from_scores, lambda_adaptive

rng=np.random.default_rng(2024)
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
def sp(a,b):
    r=spearmanr(a,b).statistic; return 1.0 if np.isnan(r) else r

# ---------- DENEY 4: lambda taramasi ----------
LAMS=np.round(np.arange(0,1.01,0.1),1)
N=1500; out_rob={l:0.0 for l in LAMS}; fidelity={l:0.0 for l in LAMS}
A_rob=A_fid=A_lam=0.0
for _ in range(N):
    m=int(rng.choice([10,25])); n=int(rng.choice([4,5])); dist=rng.choice(['uniform','normal','lognormal','beta'])
    X=gen(m,n,dist,rng); types=rng.choice([1,-1],n); types[0]=1; types[-1]=-1; w=rng.dirichlet(np.ones(n))
    Xo=inject(X,0.10,rng)
    rank_card=ranks_from_scores(cohwes_scores(X,w,types,1.0),True)   # lambda=1 (buyukluk referansi)
    for l in LAMS:
        rc=ranks_from_scores(cohwes_scores(X,w,types,l),True)
        ro=ranks_from_scores(cohwes_scores(Xo,w,types,l),True)
        out_rob[l]+=sp(rc,ro)                     # aykiri-robustluk
        fidelity[l]+=sp(rc,rank_card)             # buyukluk-sadakati (kardinal siralamaya yakinlik)
    la=lambda_adaptive(X); ra=ranks_from_scores(cohwes_scores(X,w,types,la),True)
    rao=ranks_from_scores(cohwes_scores(Xo,w,types,la),True)
    A_rob+=sp(ra,rao); A_fid+=sp(ra,rank_card); A_lam+=la.mean()
for d in (out_rob,fidelity):
    for l in LAMS: d[l]/=N
A_rob/=N; A_fid/=N; A_lam/=N

print('=== DENEY 4: lambda taramasi (N=%d) ==='%N)
print(f'{"lambda":>7}{"aykiri-robust":>16}{"buyukluk-sadakat":>18}')
for l in LAMS: print(f'{l:>7}{out_rob[l]:>16.3f}{fidelity[l]:>18.3f}')
print(f'\nCOHWES-A (uyarlanir): ort_lambda={A_lam:.3f}  aykiri-robust={A_rob:.3f}  buyukluk-sadakat={A_fid:.3f}')
print('Yorum: lambda dustukce robustluk artar ama buyukluk-sadakati azalir (odunlesim).')
print('COHWES-A bu egriler uzerinde veri-temelli bir denge noktasi secer.')

# sekil
fig,ax=plt.subplots(figsize=(6.5,4.2))
ax.plot(LAMS,[out_rob[l] for l in LAMS],'o-',label='Aykırı-değer robustluğu',color='tab:red')
ax.plot(LAMS,[fidelity[l] for l in LAMS],'s-',label='Büyüklük sadakati (kardinale yakınlık)',color='tab:blue')
ax.scatter([A_lam],[A_rob],color='tab:red',s=90,zorder=5,edgecolor='k')
ax.scatter([A_lam],[A_fid],color='tab:blue',s=90,zorder=5,edgecolor='k')
ax.annotate('COHWES-A',(A_lam,A_rob),textcoords='offset points',xytext=(6,-12),fontsize=9)
ax.set_xlabel('λ (kardinal ağırlık)'); ax.set_ylabel('Ortalama Spearman')
ax.set_title('λ taraması: robustluk–büyüklük ödünleşimi'); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig('figures/sekil_lambda_sweep.png',dpi=150); plt.close()

# ---------- DENEY 7: olcek degismezligi ----------
print('\n=== DENEY 7: olcek degismezligi ===')
N2=3000; ok=0; worst=1.0
for _ in range(N2):
    m=int(rng.integers(5,30)); n=int(rng.integers(3,8))
    X=gen(m,n,rng.choice(['uniform','lognormal','beta']),rng)
    types=rng.choice([1,-1],n); types[0]=1; types[-1]=-1; w=rng.dirichlet(np.ones(n))
    la=lambda_adaptive(X); r0=ranks_from_scores(cohwes_scores(X,w,types,la),True)
    factors=rng.uniform(1e-3,1e3,n)                     # her kritere farkli birim/olcek
    Xs=X*factors
    ls=lambda_adaptive(Xs); rs=ranks_from_scores(cohwes_scores(Xs,w,types,ls),True)
    rho=sp(r0,rs); worst=min(worst,rho)
    if np.array_equal(r0,rs): ok+=1
print(f'{N2} rastgele olcek/birim donusumunde COHWES siralamasi AYNI: {100*ok/N2:.1f}%')
print(f'En kotu Spearman: {worst:.4f}  (1.0 => tam olcek-degismez)')
print('Yorum: min-maks normalizasyon dogrusal olcek donusumune degismezdir; ordinal sira da korunur.')
print('\nSekiller: figures/sekil_lambda_sweep.png')
