# -*- coding: utf-8 -*-
"""Tablo 6 (gercek siralamayi kurtarma) icin SAW-P — deney_kurtarma ile AYNI tohumlar/senaryolar.
RNG tuketimi deney_kurtarma.run_cell ile birebir ayni sirada."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, io, sys, csv, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from cohwes_core import cohwes_scores, ranks_from_scores, sawp_rank
from simulate import gen_matrix, random_types, get_weights
from metrics import spearman
from deney_kurtarma import corrupt_subset, build_cells

def run_cell_sawp(m, n, dist, sch, reps, seed):
    rng = np.random.default_rng(seed)
    cs = cc = bs = bc = 0.0
    for _ in range(reps):
        X = gen_matrix(m, n, dist, rng); types = random_types(n, rng)
        w = get_weights(X, types, sch, rng)
        true_rank = ranks_from_scores(cohwes_scores(X, w, types, 1.0), True)
        r_clean = sawp_rank(X, w, types)
        Xc = corrupt_subset(X, rng)
        r_corr = sawp_rank(Xc, w, types)
        if r_clean is not None: cs += spearman(true_rank, r_clean); cc += 1
        if r_corr is not None: bs += spearman(true_rank, r_corr); bc += 1
    return cs, cc, bs, bc

def main():
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    cells = build_cells()
    tot = [0.0, 0, 0.0, 0]; t0 = time.perf_counter(); done = 0
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as ex:
        futs = {ex.submit(run_cell_sawp, c[1], c[2], c[3], c[4], 120, 7000 + c[0]): c for c in cells}
        for fut in as_completed(futs):
            r = fut.result()
            for i in range(4): tot[i] += r[i]
            done += 1
            if done % 60 == 0: print(f'  [{done}/{len(cells)}]', flush=True)
    c = tot[0]/tot[1]; b = tot[2]/tot[3]
    print(f'\nSAW-P kurtarma: temiz={c:.4f} bozuk={b:.4f} ortalama={(c+b)/2:.4f}')
    with open('kurtarma_sawp.csv', 'w', newline='', encoding='utf-8') as f:
        wri = csv.writer(f); wri.writerow(['method', 'temiz', 'bozuk', 'ortalama'])
        wri.writerow(['SAW-P', f'{c:.4f}', f'{b:.4f}', f'{(c+b)/2:.4f}'])
    print(f'BITTI {(time.perf_counter()-t0)/60:.1f}dk -> kurtarma_sawp.csv', flush=True)

if __name__ == '__main__':
    main()
