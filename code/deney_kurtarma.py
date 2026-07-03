# -*- coding: utf-8 -*-
"""Deney 4.4: Kismi bozulma altinda GERCEK siralamayi kurtarma (TUM yontemler, PARALEL).
Gercek (hedef) sira = temiz kardinal (COHWES lambda=1) skorlarindan.
Temiz rejim: yontem temiz X'te -> hedef sira ile Spearman.
Bozuk rejim: kriterlerin frac_cols orani bozulur (her bozuk kriterde alternatiflerin
             ratio_in_col orani mean+5*std aykiri deger) -> yontem bozuk X'te -> hedef sira ile Spearman.
Kullanim: python run_kurtarma.py  (asagidaki __main__ paralel calisir)
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, sys, io, csv, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from cohwes_core import cohwes_scores, ranks_from_scores
from simulate import gen_matrix, random_types, get_weights, all_method_ranks
from metrics import spearman

METHODS = ['COHWES-A','COHWES-05','COHWES-1','COHWES-0','SAW','TOPSIS','VIKOR',
           'COPRAS','MARCOS','CoCoSo','DNMA','SPOTIS','Borda']
FC = 0.5      # bozulan kriter orani
RI = 0.25     # bozuk kriterde aykiri deger alan alternatif orani

def corrupt_subset(X, rng, frac_cols=FC, ratio_in_col=RI):
    X = X.copy(); m, n = X.shape
    k = max(1, int(round(frac_cols * n)))
    cols = rng.choice(n, size=k, replace=False)
    for j in cols:
        col = X[:, j]; mu, sd = col.mean(), col.std() + 1e-9
        kk = max(1, int(round(ratio_in_col * m)))
        rows = rng.choice(m, size=kk, replace=False)
        X[rows, j] = mu + 5.0 * sd
    return X

def run_cell(m, n, dist, sch, reps, seed):
    """Bir grid hucresi: her yontem icin (temiz_toplam, temiz_say, bozuk_toplam, bozuk_say)."""
    rng = np.random.default_rng(seed)
    acc = {meth: [0.0, 0, 0.0, 0] for meth in METHODS}
    for _ in range(reps):
        X = gen_matrix(m, n, dist, rng); types = random_types(n, rng)
        w = get_weights(X, types, sch, rng)
        true_rank = ranks_from_scores(cohwes_scores(X, w, types, 1.0), True)
        clean = all_method_ranks(X, w, types)
        Xc = corrupt_subset(X, rng)
        corr = all_method_ranks(Xc, w, types)
        for meth in METHODS:
            if clean.get(meth) is not None:
                acc[meth][0] += spearman(true_rank, clean[meth]); acc[meth][1] += 1
            if corr.get(meth) is not None:
                acc[meth][2] += spearman(true_rank, corr[meth]); acc[meth][3] += 1
    return acc

def build_cells():
    MS=[5,10,25,50]; NS=[3,5,10]; DISTS=['uniform','normal','lognormal','beta']
    SCHEMES=['equal','entropy','critic','random','dominant']
    cells=[]; idx=0
    for m in MS:
        for n in NS:
            for d in DISTS:
                for s in SCHEMES:
                    cells.append((idx,m,n,d,s)); idx+=1
    return cells

def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--reps',type=int,default=120)
    ap.add_argument('--workers',type=int,default=max(1,(os.cpu_count() or 2)-1))
    a=ap.parse_args()
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    cells=build_cells()
    print(f"Hucre: {len(cells)} | reps={a.reps} | cekirdek={a.workers} | fc={FC} ri={RI}",flush=True)
    tot={meth:[0.0,0,0.0,0] for meth in METHODS}
    t0=time.perf_counter(); done=0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs={ex.submit(run_cell,c[1],c[2],c[3],c[4],a.reps,7000+c[0]):c for c in cells}
        for fut in as_completed(futs):
            acc=fut.result()
            for meth in METHODS:
                for i in range(4): tot[meth][i]+=acc[meth][i]
            done+=1
            if done%40==0 or done==len(cells):
                el=time.perf_counter()-t0
                print(f"  [{done}/{len(cells)}] gecen={el/60:.1f}dk ETA={el/done*(len(cells)-done)/60:.1f}dk",flush=True)
    # ortalama + CSV
    with open('kurtarma_sonuc.csv','w',newline='',encoding='utf-8') as f:
        wri=csv.writer(f); wri.writerow(['method','temiz','bozuk','ortalama'])
        print(f"\n{'Yontem':12}{'Temiz':>8}{'Bozuk':>8}{'Ort':>8}")
        for meth in METHODS:
            cs,cc,bs,bc=tot[meth]
            c=cs/cc if cc else float('nan'); b=bs/bc if bc else float('nan'); o=(c+b)/2
            wri.writerow([meth,f'{c:.4f}',f'{b:.4f}',f'{o:.4f}'])
            print(f"{meth:12}{c:8.3f}{b:8.3f}{o:8.3f}")
    print(f"\nBITTI {(time.perf_counter()-t0)/60:.1f}dk -> kurtarma_sonuc.csv",flush=True)

if __name__=='__main__':
    main()
