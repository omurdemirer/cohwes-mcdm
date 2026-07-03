# -*- coding: utf-8 -*-
"""
COHWES çekirdek motoru + benchmark sarmalayıcı + metrikler.
Yöntem: H_ij = lambda_j * C_ij + (1-lambda_j) * O_ij ; S_i = sum_j w_j H_ij
types: 1 = fayda (benefit), -1 = maliyet (cost)
"""
import numpy as np
from scipy.stats import rankdata as _rank

# ---------------- COHWES bileşenleri ----------------
def cardinal_scores(X, types):
    X = np.asarray(X, float); m, n = X.shape
    C = np.zeros((m, n))
    for j in range(n):
        col = X[:, j]; mn, mx = col.min(), col.max()
        if mx == mn:
            C[:, j] = 0.5
        elif types[j] == 1:
            C[:, j] = (col - mn) / (mx - mn)
        else:
            C[:, j] = (mx - col) / (mx - mn)
    return C

def ordinal_scores(X, types):
    X = np.asarray(X, float); m, n = X.shape
    O = np.zeros((m, n))
    for j in range(n):
        col = X[:, j]
        r = _rank(-col, method='average') if types[j] == 1 else _rank(col, method='average')
        O[:, j] = (m - r) / (m - 1) if m > 1 else 0.5
    return O

def lambda_adaptive(X, lmin=0.2, lmax=0.8):
    """Kritere-ozgu lambda_j: tau_j = std/(1.4826*MAD); lambda_j = clamp(1/tau, lmin, lmax)."""
    X = np.asarray(X, float); n = X.shape[1]; lam = np.zeros(n)
    for j in range(n):
        col = X[:, j]; s = col.std(ddof=0)
        med = np.median(col); mad = np.median(np.abs(col - med))
        if s == 0:
            lam[j] = lmax            # ayirt edici degil; kardinal/ordinal fark etmez
        elif mad == 0:
            lam[j] = lmin            # std'yi aykiri degerler suruyor -> ordinale yaslan
        else:
            tau = s / (1.4826 * mad)
            lam[j] = min(lmax, max(lmin, 1.0 / tau))
    return lam

def cohwes_scores(X, w, types, lam):
    C = cardinal_scores(X, types); O = ordinal_scores(X, types)
    lam = np.atleast_1d(np.asarray(lam, float))
    if lam.size == 1:
        lam = np.full(X.shape[1], lam[0])
    H = lam * C + (1 - lam) * O
    return H @ np.asarray(w, float)

def borda_scores(X, w, types):
    """Agirlikli sira-temelli (Borda turu) skor."""
    return ordinal_scores(X, types) @ np.asarray(w, float)

def ranks_from_scores(scores, higher_better=True):
    """1 = en iyi. Esitlikte ortalama sira."""
    s = np.asarray(scores, float)
    return _rank(-s if higher_better else s, method='average')

# ---------------- DNMA (Liao & Wu, 2020) — birebir ----------------
def dnma_scores(X, w, types, phi=0.5, model_w=(1/3, 1/3, 1/3)):
    """
    Double Normalization-based Multiple Aggregation (crisp uyarlama).
    Hedef r_j: fayda->max, maliyet->min. y1 dogrusal, y2 vektor (hedef tabanli).
    CCM (u1, agirlikli toplam, y1, omega~), UCM (u2, regret max, y1, omega~),
    ICM (u3, geometrik, y2, omega). u^N vektor normalizasyonu, sonra /max.
    Nihai N_i: agirlikli Oklid mesafe operatoru. N_i buyuk -> iyi.
    """
    X = np.asarray(X, float); w = np.asarray(w, float); types = np.asarray(types, int)
    m, n = X.shape
    r = np.array([X[:, j].max() if types[j] == 1 else X[:, j].min() for j in range(n)])
    d = np.abs(X - r)                                   # d_ij
    # y1: hedef tabanli dogrusal
    dmax = d.max(axis=0); dmax = np.where(dmax == 0, 1.0, dmax)
    y1 = 1 - d / dmax
    # y2: hedef tabanli vektor
    denom = np.sqrt((X**2).sum(axis=0) + r**2); denom = np.where(denom == 0, 1.0, denom)
    y2 = 1 - np.abs(X - r) / denom
    y2 = np.clip(y2, 1e-9, 1.0)
    # std ile ayarlanmis agirlik (y1 sutun std'si)
    sig = y1.std(axis=0, ddof=0)
    if sig.sum() == 0:
        wt = w.copy()
    else:
        wsig = sig / sig.sum()
        num = np.sqrt(wsig) * w
        wt = num / num.sum() if num.sum() > 0 else w.copy()
    # uc model
    u1 = y1 @ wt                                        # CCM (yuksek iyi)
    u2 = np.max(wt * (1 - y1), axis=1)                  # UCM (dusuk iyi, regret)
    u3 = np.prod(y2 ** w, axis=1)                       # ICM (yuksek iyi)
    def vnorm(u):
        nrm = np.sqrt((u**2).sum()); return u / nrm if nrm > 0 else u
    u1N, u2N, u3N = vnorm(u1), vnorm(u2), vnorm(u3)
    def sc(uN):  # /max olceklendirme
        mx = uN.max(); return uN / mx if mx > 0 else uN
    u1s, u2s, u3s = sc(u1N), sc(u2N), sc(u3N)
    r1 = _rank(-u1, method='average')                  # u1 yuksek iyi
    r2 = _rank(u2, method='average')                   # u2 dusuk iyi
    r3 = _rank(-u3, method='average')                  # u3 yuksek iyi
    w1, w2, w3 = model_w
    t1 = w1 * np.sqrt(phi * u1s**2 + (1 - phi) * ((m - r1 + 1) / m)**2)
    t2 = w2 * np.sqrt(phi * u2s**2 + (1 - phi) * (r2 / m)**2)
    t3 = w3 * np.sqrt(phi * u3s**2 + (1 - phi) * ((m - r3 + 1) / m)**2)
    return t1 - t2 + t3                                 # N_i (yuksek iyi)

# ---------------- Objektif agirliklar ----------------
def weights_entropy(X, types):
    X = np.asarray(X, float).copy()
    # fayda yonune cevir (maliyet -> 1/x mantigi yerine pozitif normalizasyon icin shift)
    Xp = X - X.min(axis=0) + 1e-9
    P = Xp / Xp.sum(axis=0)
    k = 1.0 / np.log(X.shape[0])
    E = -k * np.nansum(P * np.log(P + 1e-12), axis=0)
    d = 1 - E
    return d / d.sum()

def weights_critic(X, types):
    X = np.asarray(X, float)
    C = cardinal_scores(X, types)             # [0,1] fayda yonlu
    std = C.std(axis=0, ddof=0)
    corr = np.corrcoef(C, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    if corr.ndim == 0:
        corr = np.array([[1.0]])
    conflict = np.sum(1 - corr, axis=0)
    info = std * conflict
    if info.sum() == 0:
        return np.full(X.shape[1], 1.0 / X.shape[1])
    return info / info.sum()

# ---------------- Benchmark sarmalayici (pymcdm) ----------------
from pymcdm.methods import TOPSIS, VIKOR, COPRAS, MARCOS, COCOSO, SPOTIS, WSM, ARAS

# nesneleri bir kez olustur (her cagrida yeniden olusturma yuku kalksin)
_TOPSIS, _VIKOR, _COPRAS, _MARCOS, _COCOSO, _WSM, _ARAS = (
    TOPSIS(), VIKOR(), COPRAS(), MARCOS(), COCOSO(), WSM(), ARAS())

def _spotis_bounds(X):
    X = np.asarray(X, float)
    lo = X.min(axis=0); hi = X.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    return np.column_stack([lo - 0.0 * span, hi + 0.0 * span])

def _safe_rank(pref, higher_better=True):
    """Skor non-finite (inf/nan) ise None dondur (yontem o iterasyonda tanimsiz)."""
    pref = np.asarray(pref, float)
    if not np.all(np.isfinite(pref)):
        return None
    return ranks_from_scores(pref, higher_better)

def benchmark_ranks(X, w, types, bounds=None):
    """Tum benchmark yontemler icin {ad: sira-vektoru veya None} dondurur (1=en iyi).
    None: yontem o veride tanimsiz ( or. CoCoSo dejenere durum). bounds verilirse SPOTIS sabit sinir kullanir."""
    X = np.asarray(X, float); w = np.asarray(w, float); types = np.asarray(types, int)
    out = {}
    out['SAW'] = _safe_rank(_WSM(X, w, types), True)
    out['TOPSIS'] = _safe_rank(_TOPSIS(X, w, types), True)
    out['VIKOR'] = _safe_rank(_VIKOR(X, w, types), False)   # Q dusuk iyi
    out['COPRAS'] = _safe_rank(_COPRAS(X, w, types), True)
    out['MARCOS'] = _safe_rank(_MARCOS(X, w, types), True)
    out['CoCoSo'] = _safe_rank(_COCOSO(X, w, types), True)  # standart (sadik); dejenere -> None
    sb = _spotis_bounds(X) if bounds is None else np.asarray(bounds, float)
    out['SPOTIS'] = _safe_rank(SPOTIS(sb)(X, w, types), False)  # dusuk iyi
    out['DNMA'] = _safe_rank(dnma_scores(X, w, types), True)
    out['Borda'] = _safe_rank(borda_scores(X, w, types), True)
    return out

def aras_rank(X, w, types):
    return ranks_from_scores(_ARAS(X, np.asarray(w,float), np.asarray(types,int)), True)

# ---------------- SAW-P: yuzdelik-winsorize normalizasyonlu SAW (robust-normalizasyon taban cizgisi) ----------------
def sawp_scores(X, w, types, q=0.05):
    """Her kriteri [Q_q, Q_{1-q}] araligina winsorize edip min-maks normalize eden SAW.
    Amac: 'kazanim ordinal bilesenden mi, robust normalizasyondan mi?' sorusunu test etmek."""
    X = np.asarray(X, float); m, n = X.shape
    C = np.zeros((m, n))
    for j in range(n):
        col = X[:, j]
        lo = np.quantile(col, q); hi = np.quantile(col, 1 - q)
        c = np.clip(col, lo, hi)
        span = hi - lo
        if span == 0:
            C[:, j] = 0.5
        elif types[j] == 1:
            C[:, j] = (c - lo) / span
        else:
            C[:, j] = (hi - c) / span
    return C @ np.asarray(w, float)

def sawp_rank(X, w, types):
    return _safe_rank(sawp_scores(X, w, types), True)
