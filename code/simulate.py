# -*- coding: utf-8 -*-
"""Monte Carlo veri uretimi, agirlik semalari ve hucre metrik toplama."""
import warnings
warnings.filterwarnings('ignore')   # pymcdm/scipy RuntimeWarning'lari sustur (dejenere durumlar zaten ele aliniyor)
import numpy as np
from cohwes_core import (benchmark_ranks, cohwes_scores, ranks_from_scores,
                         lambda_adaptive, weights_entropy, weights_critic, _spotis_bounds)

# ---------------- veri uretimi ----------------
def gen_matrix(m, n, dist, rng):
    if dist == 'uniform':
        X = rng.uniform(1, 100, (m, n))
    elif dist == 'normal':
        X = np.clip(rng.normal(50, 15, (m, n)), 1, None)
    elif dist == 'lognormal':
        X = rng.lognormal(3.0, 0.5, (m, n))
    elif dist == 'beta':
        X = rng.beta(2, 5, (m, n)) * 100 + 1
    else:
        raise ValueError(dist)
    return X

def random_types(n, rng):
    t = rng.choice([1, -1], size=n, p=[0.6, 0.4])
    if n >= 2:
        t[0] = 1            # en az bir fayda
        t[-1] = -1          # en az bir maliyet (COPRAS gereksinimi)
    return t

def inject_outliers(X, ratio, rng):
    if ratio <= 0: return X
    X = X.copy(); m, n = X.shape
    k = int(round(ratio * m * n))
    if k == 0: return X
    cells = rng.choice(m * n, size=k, replace=False)
    for c in cells:
        i, j = divmod(c, n)
        col = X[:, j]
        X[i, j] = col.mean() + 5.0 * (col.std() + 1e-9)
    return X

def get_weights(X, types, scheme, rng):
    n = X.shape[1]
    if scheme == 'equal':
        w = np.full(n, 1.0 / n)
    elif scheme == 'entropy':
        w = weights_entropy(X, types)
    elif scheme == 'critic':
        w = weights_critic(X, types)
    elif scheme == 'random':
        w = rng.dirichlet(np.ones(n))
    elif scheme == 'dominant':
        w = np.full(n, 0.5 / (n - 1)) if n > 1 else np.array([1.0])
        w[0] = 0.5
    else:
        raise ValueError(scheme)
    return w / w.sum()

# ---------------- yontem seti (sira vektorleri) ----------------
def all_method_ranks(X, w, types, bounds=None):
    out = benchmark_ranks(X, w, types, bounds=bounds)   # 10 benchmark (DNMA, SPOTIS dahil)
    lam_a = lambda_adaptive(X)
    out['COHWES-A'] = ranks_from_scores(cohwes_scores(X, w, types, lam_a), True)
    out['COHWES-1'] = ranks_from_scores(cohwes_scores(X, w, types, 1.0), True)  # kardinal
    out['COHWES-0'] = ranks_from_scores(cohwes_scores(X, w, types, 0.0), True)  # ordinal
    out['COHWES-05'] = ranks_from_scores(cohwes_scores(X, w, types, 0.5), True) # sabit
    return out

# ---------------- tek iterasyon tam is yuku ----------------
def one_iteration(m, n, dist, scheme, outlier_ratio, rng):
    """Taban + aykiri-deger varyanti + sira tersliği (ekle/cikar) = gercek is yuku."""
    X = gen_matrix(m, n, dist, rng)
    types = random_types(n, rng)
    w = get_weights(X, types, scheme, rng)
    base = all_method_ranks(X, w, types)
    # aykiri deger varyanti
    Xo = inject_outliers(X, outlier_ratio, rng) if outlier_ratio > 0 else X
    if outlier_ratio > 0:
        outr = all_method_ranks(Xo, get_weights(Xo, types, scheme, rng), types)
    # sira tersliği: alternatif ekle
    xnew = gen_matrix(1, n, dist, rng)
    Xadd = np.vstack([X, xnew])
    addr = all_method_ranks(Xadd, get_weights(Xadd, types, scheme, rng), types)
    # sira tersliği: alternatif cikar (rastgele, en iyi degil)
    drop = rng.integers(0, m)
    Xrem = np.delete(X, drop, axis=0)
    remr = all_method_ranks(Xrem, get_weights(Xrem, types, scheme, rng), types)
    return base  # (metrik hesabi tam surumde; burada zamanlama icin yeterli)

# ---------------- hucre metrik toplama (tam simulasyon) ----------------
from scipy.stats import rankdata as _rd
from metrics import spearman, kendall, top1_stable, topk_overlap, mean_abs_rank_change

def _rel(ranks, idx=None):
    r = ranks if idx is None else ranks[idx]
    return _rd(r, method='average')

def run_cell(m, n, dist, scheme, outlier_ratio, reps, seed):
    """Bir grid hucresi: reps tekrar, yontem basina metrik ortalamalari."""
    rng = np.random.default_rng(seed)
    acc = {}  # method -> dict of metric lists
    for _ in range(reps):
        X = gen_matrix(m, n, dist, rng)
        types = random_types(n, rng)
        w = get_weights(X, types, scheme, rng)
        bnd = _spotis_bounds(X)                          # SPOTIS sinirlari iterasyonda SABIT
        base = all_method_ranks(X, w, types, bounds=bnd)
        # Klasik RR/aykiri testi: AGIRLIK ve KRITER SABIT; yalnizca veri/alternatif degisir.
        # aykiri varyant
        Xo = inject_outliers(X, outlier_ratio, rng)
        outr = all_method_ranks(Xo, w, types, bounds=bnd) if outlier_ratio > 0 else base
        # RR ekle
        Xadd = np.vstack([X, gen_matrix(1, n, dist, rng)])
        addr = all_method_ranks(Xadd, w, types, bounds=bnd)
        # RR cikar (rastgele)
        drop = int(rng.integers(0, m)); keep = [i for i in range(m) if i != drop]
        Xrem = np.delete(X, drop, axis=0)
        remr = all_method_ranks(Xrem, w, types, bounds=bnd)
        for meth, br in base.items():
            d = acc.setdefault(meth, {k: [] for k in
                ['rr_add','rr_rem','rr_any','rr_add_spear','rr_rem_spear',
                 'out_spear','out_top1','out_mac','undef']})
            # yontem bu iterasyonda tanimsizsa (dejenere -> None) atla, say
            if br is None or outr.get(meth) is None or addr.get(meth) is None or remr.get(meth) is None:
                d['undef'].append(1); continue
            d['undef'].append(0)
            br_rel = _rel(br)
            add_rel = _rel(addr[meth][:m])               # eklenenin disindaki ilk m
            rem_base_rel = _rel(br, keep); rem_new_rel = _rel(remr[meth])
            add_rev = int(not np.array_equal(br_rel, add_rel))
            rem_rev = int(not np.array_equal(rem_base_rel, rem_new_rel))
            d['rr_add'].append(add_rev); d['rr_rem'].append(rem_rev)
            d['rr_any'].append(int(add_rev or rem_rev))
            d['rr_add_spear'].append(spearman(br_rel, add_rel))      # 1=hic terslik yok
            d['rr_rem_spear'].append(spearman(rem_base_rel, rem_new_rel))
            d['out_spear'].append(spearman(br, outr[meth]))
            d['out_top1'].append(top1_stable(br, outr[meth]))
            d['out_mac'].append(mean_abs_rank_change(br, outr[meth]))
    rows = []
    for meth, d in acc.items():
        row = dict(m=m, n=n, dist=dist, scheme=scheme, outlier=outlier_ratio, method=meth, reps=reps)
        row['undef_rate'] = float(np.mean(d['undef'])) if d['undef'] else 0.0
        for k in ['rr_add','rr_rem','rr_any','rr_add_spear','rr_rem_spear','out_spear','out_top1','out_mac']:
            row[k] = float(np.mean(d[k])) if len(d[k]) > 0 else float('nan')   # gecerli iter ortalamasi
        rows.append(row)
    return rows

# ---------------- zamanlama pilotu ----------------
if __name__ == '__main__':
    import time, io, sys
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    rng = np.random.default_rng(42)
    print("Per-iterasyon zamanlama (taban+aykiri+RR ekle/cikar), n=5, uniform, entropy, %5 aykiri")
    per_m = {}
    for m in [5, 10, 25, 50, 100]:
        reps = 20 if m <= 50 else 10
        t0 = time.perf_counter()
        for _ in range(reps):
            one_iteration(m, 5, 'uniform', 'entropy', 0.05, rng)
        dt = (time.perf_counter() - t0) / reps
        per_m[m] = dt
        print(f"  m={m:3}  ~{dt*1000:7.1f} ms/iterasyon")
    # tam grid tahmini
    # grid: m(5) x n(3) x dist(4) x scheme(5) x outlier(3) = 900 hucre; m basina 180 hucre
    reps_full = 1000
    cells_per_m = 3 * 4 * 5 * 3  # 180
    total = sum(per_m[m] * cells_per_m * reps_full for m in per_m)
    print(f"\nGrid: 900 hucre x {reps_full} tekrar = 900,000 iterasyon")
    print(f"TAHMINI TOPLAM (tek cekirdek): {total/60:.1f} dakika  (~{total/3600:.2f} saat)")
    print("Not: n=10 hucreleri n=5'ten yavas; gercek sure ~1.3-1.6x olabilir.")
