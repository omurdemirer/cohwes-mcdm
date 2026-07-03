# -*- coding: utf-8 -*-
"""Siralama karsilastirma metrikleri."""
import numpy as np
from scipy.stats import spearmanr, kendalltau

def spearman(r1, r2):
    if len(r1) < 2: return 1.0
    rho = spearmanr(r1, r2).statistic
    return 1.0 if np.isnan(rho) else float(rho)

def kendall(r1, r2):
    if len(r1) < 2: return 1.0
    t = kendalltau(r1, r2).statistic
    return 1.0 if np.isnan(t) else float(t)

def top1_stable(r1, r2):
    return int(np.argmin(r1) == np.argmin(r2))

def topk_overlap(r1, r2, k=3):
    k = min(k, len(r1))
    s1 = set(np.argsort(r1)[:k]); s2 = set(np.argsort(r2)[:k])
    return len(s1 & s2) / k

def mean_abs_rank_change(r1, r2, idx=None):
    r1 = np.asarray(r1, float); r2 = np.asarray(r2, float)
    if idx is not None:
        r1 = r1[idx]; r2 = r2[idx]
    # yeniden 1..k sirasina indirge (goreli sira)
    from scipy.stats import rankdata
    a = rankdata(r1); b = rankdata(r2)
    return float(np.mean(np.abs(a - b)))
