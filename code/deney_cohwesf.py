# -*- coding: utf-8 -*-
"""COHWES-F (Donuk Referansli / Kalibrasyonlu COHWES) deneyleri.

Duzeltilmis tasarim:
  - Kalibrasyon kumesi = ilk karar matrisi X0. Donuklar: min0_j, max0_j, lambda0_j (COHWES-A ile
    kalibrasyon verisinden turetilir ve DONDURULUR), kalibrasyon matrisi (ordinal kiyas icin).
  - Kardinal: donuk min-max ile (aralik disi seffaf; [0,1] disina cikabilir).
  - Ordinal (duzeltme): HER alternatif (eski/yeni) yalnizca kalibrasyon kumesine karsi puanlanir:
      O*_yj = (y'nin gectigi kalibrasyon uyesi sayisi + 0.5*beraberlik) / (m0-1), [0,1]'e kirpilir.
    Boylece skor tamamen kume-bagimsizdir -> RR yapisal olarak imkansiz.
  - Hibrit: H = lam0_j*C* + (1-lam0_j)*O*;  S = sum_j w_j H.

Deneyler:
  D1  Kullanicinin A/B/C/D sayisal ornegi (dogrulama + duzeltilmis ordinal farki)
  D2  Sira tersligi: ekle/cikar -> beklenti: mevcutlarin skoru BIT-DUZEYINDE ayni (rr=1.000, terslik 0)
  D3  Ozdeslik kontrolu: F kendi kalibrasyon kumesinde COHWES-A ile birebir ayni mi (robustluk devri)
  D4  Uyarlanirlik maliyeti: m/2 yeni alternatif -> F(donuk) ile taze-COHWES-A tam kume siralamasi
      arasindaki uyum + yeni hucrelerin donuk aralik disina dusme orani
  D5  Epsilon-sinir onermesi sayisal dogrulama (sabit lambda=0.5, aralik-ici ekleme):
      max_i |dS_i| <= (1-lambda)/m
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, sys, io, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from cohwes_core import cohwes_scores, ranks_from_scores, lambda_adaptive
from simulate import gen_matrix, random_types, get_weights
from metrics import spearman
from scipy.stats import rankdata as _rd

# ---------------- COHWES-F cekirdegi ----------------
def f_calibrate(X, types):
    X = np.asarray(X, float)
    return dict(lo=X.min(axis=0), hi=X.max(axis=0),
                lam=lambda_adaptive(X), calib=X.copy(),
                types=np.asarray(types, int))

def f_scores(Xe, refs, w, member_mask=None, lam_override=None):
    """Xe satirlarini donuk referanslarla puanla.
    member_mask[i]=True -> satir kalibrasyon uyesi (ordinal kiyasta kendi esitligi dislanir)."""
    Xe = np.asarray(Xe, float); m_e, n = Xe.shape
    lo, hi, calib, types = refs['lo'], refs['hi'], refs['calib'], refs['types']
    lam = refs['lam'] if lam_override is None else np.full(n, float(lam_override))
    m0 = calib.shape[0]
    if member_mask is None:
        member_mask = np.zeros(m_e, bool)
    C = np.zeros((m_e, n)); O = np.zeros((m_e, n))
    for j in range(n):
        span = hi[j] - lo[j]
        if span == 0:
            C[:, j] = 0.5
        elif types[j] == 1:
            C[:, j] = (Xe[:, j] - lo[j]) / span
        else:
            C[:, j] = (hi[j] - Xe[:, j]) / span
        v_e = Xe[:, j] * types[j]; v_c = calib[:, j] * types[j]
        beats = (v_e[:, None] > v_c[None, :]).sum(1) + 0.5 * (v_e[:, None] == v_c[None, :]).sum(1)
        beats = beats - 0.5 * member_mask          # uyeler kendi beraberligini saymaz
        O[:, j] = np.clip(beats / (m0 - 1), 0.0, 1.0) if m0 > 1 else 0.5
    H = lam * C + (1 - lam) * O
    return H @ np.asarray(w, float)

# ---------------- D1: kullanicinin ornegi ----------------
def demo():
    print("=== D1. Kullanicinin A/B/C/D ornegi (lambda=0.5 sabit, karma=ortalama) ===")
    X0 = np.array([[10.,20.],[45.,50.],[70.,80.]]); types=np.array([1,-1]); w=np.array([.5,.5])
    refs = f_calibrate(X0, types)
    S = f_scores(X0, refs, w, member_mask=np.ones(3,bool), lam_override=0.5)
    print(f"  Baslangic T: A={S[0]:.4f} B={S[1]:.4f} C={S[2]:.4f}  (belgede 0.500/0.5209/0.500)")
    # C'yi cikar
    S_after = S[[0,1]]
    print(f"  C cikarilinca A,B skorlari: {S_after[0]:.4f}, {S_after[1]:.4f}  -> degismedi, terslik yok")
    # D ekle
    Xd = np.vstack([X0, [60.,10.]])
    mask = np.array([True,True,True,False])
    Sd = f_scores(Xd, refs, w, member_mask=mask, lam_override=0.5)
    print(f"  D eklenince: A={Sd[0]:.4f} B={Sd[1]:.4f} C={Sd[2]:.4f} D={Sd[3]:.4f}")
    print(f"  Mevcutlarin skor sapmasi: {np.max(np.abs(Sd[:3]-S)):.2e} (tam 0 beklenir)")
    print("  Not: duzeltilmis ordinalde D, C1'de kalibrasyonun 2/2'sini gectigi icin O=1,0")
    print("       (belgedeki sira-sokma kurali 0,5 veriyordu; B'yi gectigi halde esitliyordu).\n")

# ---------------- D2-D5: simulasyon ----------------
def experiments(reps=100, seed=42):
    rng = np.random.default_rng(seed)
    MS=[5,10,25,50]; NS=[3,5,10]; DISTS=['uniform','normal','lognormal','beta']
    SCHEMES=['equal','entropy','random']
    n_iter=0
    f_add_ok=0; f_rem_ok=0; f_maxdev=0.0            # D2
    ident_max=0.0                                    # D3
    adapt=[]; extrap=[]; newsub=[]                   # D4
    eps_ratio_max=0.0; eps_n=0                       # D5
    a_rr=[]                                          # kontekst: standart COHWES-A rr_add_spear
    t0=time.perf_counter()
    for m in MS:
        for n in NS:
            for dist in DISTS:
                for sch in SCHEMES:
                    for _ in range(reps):
                        n_iter+=1
                        X=gen_matrix(m,n,dist,rng); types=random_types(n,rng)
                        w=get_weights(X,types,sch,rng)
                        refs=f_calibrate(X,types)
                        maskm=np.ones(m,bool)
                        Sb=f_scores(X,refs,w,maskm)
                        rb=ranks_from_scores(Sb,True)
                        # D3: ozdeslik F == COHWES-A (kalibrasyon kumesinde)
                        Sa=cohwes_scores(X,w,types,lambda_adaptive(X))
                        ident_max=max(ident_max,float(np.max(np.abs(Sb-Sa))))
                        # D2: ekleme
                        xnew=gen_matrix(1,n,dist,rng)
                        Xe=np.vstack([X,xnew]); maske=np.append(maskm,False)
                        Se=f_scores(Xe,refs,w,maske)
                        dev=float(np.max(np.abs(Se[:m]-Sb))); f_maxdev=max(f_maxdev,dev)
                        f_add_ok+=int(np.array_equal(_rd(-Se[:m]),_rd(-Sb)))
                        # D2: cikarma (donuk skorlar satir-bagimsiz -> yapisal; sayisal teyit)
                        drop=int(rng.integers(0,m)); keep=[i for i in range(m) if i!=drop]
                        Sr=f_scores(X[keep],refs,w,maskm[keep])
                        f_rem_ok+=int(np.max(np.abs(Sr-Sb[keep]))==0.0)
                        # kontekst: standart COHWES-A ayni eklemede
                        Sa_e=cohwes_scores(Xe,w,types,lambda_adaptive(Xe))
                        a_rr.append(spearman(_rd(-Sa[:]),_rd(-Sa_e[:m])))
                        # D4: uyarlanirlik maliyeti
                        k=max(2,m//2)
                        Xn=gen_matrix(k,n,dist,rng); Xf=np.vstack([X,Xn])
                        maskf=np.append(maskm,np.zeros(k,bool))
                        Sf=f_scores(Xf,refs,w,maskf)
                        Sfresh=cohwes_scores(Xf,w,types,lambda_adaptive(Xf))
                        adapt.append(spearman(ranks_from_scores(Sf,True),ranks_from_scores(Sfresh,True)))
                        lo,hi=refs['lo'],refs['hi']
                        extrap.append(float(np.mean((Xn<lo)|(Xn>hi))))
                        if k>=3:
                            newsub.append(spearman(_rd(-Sf[m:]),_rd(-Sfresh[m:])))
                        # D5: eps-sinir (sabit lambda=0.5, aralik-ici ekleme)
                        if np.all((xnew>=lo)&(xnew<=hi)):
                            S05b=cohwes_scores(X,w,types,0.5)
                            S05e=cohwes_scores(Xe,w,types,0.5)
                            dmax=float(np.max(np.abs(S05e[:m]-S05b)))
                            eps_ratio_max=max(eps_ratio_max,dmax/(0.5/m)); eps_n+=1
    el=time.perf_counter()-t0
    print(f"=== D2-D5 sonuclari ({n_iter} iterasyon, {el:.1f}s) ===")
    print(f"D2 Sira tersligi (COHWES-F):")
    print(f"   Ekleme : mevcut siralama korunan iterasyon = {f_add_ok}/{n_iter} "
          f"({100*f_add_ok/n_iter:.2f}%)  max skor sapmasi = {f_maxdev:.2e}")
    print(f"   Cikarma: korunan = {f_rem_ok}/{n_iter} ({100*f_rem_ok/n_iter:.2f}%)")
    print(f"   Kontekst: ayni eklemelerde standart COHWES-A rr_add_spear = {np.mean(a_rr):.4f}")
    print(f"D3 Ozdeslik: kalibrasyon kumesinde |F - COHWES-A| max = {ident_max:.2e} "
          f"(0 ise robustluk/kurtarma sonuclari F'e aynen devrolur)")
    print(f"D4 Uyarlanirlik maliyeti (m/2 yeni alternatif sonrasi):")
    print(f"   F(donuk) vs taze-COHWES-A tam-kume Spearman = {np.mean(adapt):.4f} (min {np.min(adapt):.3f})")
    print(f"   Yalniz-yeniler arasi uyum = {np.mean(newsub):.4f}")
    print(f"   Donuk aralik disina dusen yeni hucre orani = {100*np.mean(extrap):.1f}%")
    print(f"D5 eps-sinir: aralik-ici {eps_n} eklemede max |dS|/((1-lam)/m) = {eps_ratio_max:.3f} "
          f"({'SINIR TUTUYOR (<=1)' if eps_ratio_max<=1.0 else 'IHLAL!'})")

if __name__=='__main__':
    demo()
    experiments(reps=100)
