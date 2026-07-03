# -*- coding: utf-8 -*-
"""SAW-P (winsorize min-maks SAW) icin ana Monte Carlo — run_simulation ile AYNI tohumlar/senaryolar.
RNG tuketimi simulate.run_cell ile birebir ayni sirada yapilir; boylece ayni matrisler uretilir.
Cikti: results_sawp.csv (ayni alan yapisi, method='SAW-P')."""
import warnings; warnings.filterwarnings('ignore')
import argparse, csv, os, sys, time, io
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.stats import rankdata as _rd
from simulate import gen_matrix, random_types, inject_outliers, get_weights
from cohwes_core import sawp_rank, _spotis_bounds
from metrics import spearman, top1_stable, mean_abs_rank_change

M_LEVELS = [5, 10, 25, 50, 100]
N_LEVELS = [3, 5, 10]
DISTS = ['uniform', 'normal', 'lognormal', 'beta']
SCHEMES = ['equal', 'entropy', 'critic', 'random', 'dominant']
OUTLIERS = [0.0, 0.05, 0.10]
OUT_CSV = 'results_sawp.csv'
FIELDS = ['m','n','dist','scheme','outlier','method','reps','undef_rate',
          'rr_add','rr_rem','rr_any','rr_add_spear','rr_rem_spear',
          'out_spear','out_top1','out_mac']

def _rel(ranks, idx=None):
    r = ranks if idx is None else ranks[idx]
    return _rd(r, method='average')

def run_cell_sawp(m, n, dist, scheme, outlier_ratio, reps, seed):
    """simulate.run_cell ile ayni RNG sirasi; yalnizca SAW-P hesaplanir."""
    rng = np.random.default_rng(seed)
    d = {k: [] for k in ['rr_add','rr_rem','rr_any','rr_add_spear','rr_rem_spear',
                         'out_spear','out_top1','out_mac','undef']}
    for _ in range(reps):
        X = gen_matrix(m, n, dist, rng)
        types = random_types(n, rng)
        w = get_weights(X, types, scheme, rng)
        bnd = _spotis_bounds(X)                      # RNG tuketmez; siralama korunsun diye birakildi
        br = sawp_rank(X, w, types)
        Xo = inject_outliers(X, outlier_ratio, rng)
        outr = sawp_rank(Xo, w, types) if outlier_ratio > 0 else br
        Xadd = np.vstack([X, gen_matrix(1, n, dist, rng)])
        addr = sawp_rank(Xadd, w, types)
        drop = int(rng.integers(0, m)); keep = [i for i in range(m) if i != drop]
        Xrem = np.delete(X, drop, axis=0)
        remr = sawp_rank(Xrem, w, types)
        if br is None or outr is None or addr is None or remr is None:
            d['undef'].append(1); continue
        d['undef'].append(0)
        br_rel = _rel(br)
        add_rel = _rel(addr[:m])
        rem_base_rel = _rel(br, keep); rem_new_rel = _rel(remr)
        add_rev = int(not np.array_equal(br_rel, add_rel))
        rem_rev = int(not np.array_equal(rem_base_rel, rem_new_rel))
        d['rr_add'].append(add_rev); d['rr_rem'].append(rem_rev)
        d['rr_any'].append(int(add_rev or rem_rev))
        d['rr_add_spear'].append(spearman(br_rel, add_rel))
        d['rr_rem_spear'].append(spearman(rem_base_rel, rem_new_rel))
        d['out_spear'].append(spearman(br, outr))
        d['out_top1'].append(top1_stable(br, outr))
        d['out_mac'].append(mean_abs_rank_change(br, outr))
    row = dict(m=m, n=n, dist=dist, scheme=scheme, outlier=outlier_ratio, method='SAW-P', reps=reps)
    row['undef_rate'] = float(np.mean(d['undef'])) if d['undef'] else 0.0
    for k in ['rr_add','rr_rem','rr_any','rr_add_spear','rr_rem_spear','out_spear','out_top1','out_mac']:
        row[k] = float(np.mean(d[k])) if len(d[k]) > 0 else float('nan')
    return row

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    cells = []
    idx = 0
    for m in M_LEVELS:
        for n in N_LEVELS:
            for dd in DISTS:
                for s in SCHEMES:
                    for o in OUTLIERS:
                        cells.append((idx, m, n, dd, s, o)); idx += 1
    print(f'Hucre: {len(cells)} | reps={a.reps} | cekirdek={a.workers}', flush=True)
    fout = open(OUT_CSV, 'w', newline='', encoding='utf-8')
    wcsv = csv.DictWriter(fout, fieldnames=FIELDS); wcsv.writeheader()
    t0 = time.perf_counter(); done = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(run_cell_sawp, c[1], c[2], c[3], c[4], c[5], a.reps, 1000 + c[0]): c for c in cells}
        for fut in as_completed(futs):
            wcsv.writerow(fut.result()); fout.flush(); done += 1
            if done % 100 == 0 or done == len(cells):
                el = time.perf_counter() - t0
                print(f'  [{done}/{len(cells)}] gecen={el/60:.1f}dk ETA={el/done*(len(cells)-done)/60:.1f}dk', flush=True)
    fout.close()
    print(f'BITTI -> {OUT_CSV}', flush=True)

if __name__ == '__main__':
    main()
