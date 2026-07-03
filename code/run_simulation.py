# -*- coding: utf-8 -*-
"""
COHWES Monte Carlo ana simulasyonu — bagimsiz, paralel, resumable.
Kullanim:
    python run_simulation.py                # tam: 1000 tekrar
    python run_simulation.py --reps 20      # hizli pilot
    python run_simulation.py --workers 8    # cekirdek sayisi
Cikti: results_montecarlo.csv  (kesintiden devam eder; var olan hucreleri atlar)
Gereksinim: numpy scipy pandas pymcdm
"""
import argparse, csv, os, sys, time, io
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from simulate import run_cell

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

M_LEVELS = [5, 10, 25, 50, 100]
N_LEVELS = [3, 5, 10]
DISTS = ['uniform', 'normal', 'lognormal', 'beta']
SCHEMES = ['equal', 'entropy', 'critic', 'random', 'dominant']
OUTLIERS = [0.0, 0.05, 0.10]
OUT_CSV = 'results_montecarlo.csv'
FIELDS = ['m','n','dist','scheme','outlier','method','reps','undef_rate',
          'rr_add','rr_rem','rr_any','rr_add_spear','rr_rem_spear',
          'out_spear','out_top1','out_mac']

def build_cells():
    cells = []
    idx = 0
    for m in M_LEVELS:
        for n in N_LEVELS:
            for d in DISTS:
                for s in SCHEMES:
                    for o in OUTLIERS:
                        cells.append((idx, m, n, d, s, o)); idx += 1
    return cells

def cell_key(m, n, d, s, o):
    return f"{m}|{n}|{d}|{s}|{o}"

def load_done():
    done = set()
    if os.path.exists(OUT_CSV):
        with open(OUT_CSV, newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                done.add(cell_key(int(r['m']), int(r['n']), r['dist'], r['scheme'], float(r['outlier'])))
    return done

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    cells = build_cells()
    done = load_done()
    todo = [c for c in cells if cell_key(c[1],c[2],c[3],c[4],c[5]) not in done]
    print(f"Toplam hucre: {len(cells)} | tamamlanmis: {len(done)} | yapilacak: {len(todo)}")
    print(f"Tekrar: {args.reps} | cekirdek: {args.workers}")
    if not todo:
        print("Tum hucreler tamam. CSV hazir:", OUT_CSV); return

    new_file = not os.path.exists(OUT_CSV)
    fout = open(OUT_CSV, 'a', newline='', encoding='utf-8')
    writer = csv.DictWriter(fout, fieldnames=FIELDS)
    if new_file: writer.writeheader()

    t0 = time.perf_counter(); completed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_cell, c[1], c[2], c[3], c[4], c[5], args.reps, 1000+c[0]): c for c in todo}
        for fut in as_completed(futs):
            rows = fut.result()
            for row in rows: writer.writerow(row)
            fout.flush()
            completed += 1
            el = time.perf_counter() - t0
            rate = el / completed
            eta = rate * (len(todo) - completed)
            print(f"  [{completed}/{len(todo)}] {cell_key(*futs[fut][1:])}  "
                  f"gecen={el/60:.1f}dk  ETA={eta/60:.1f}dk", flush=True)
    fout.close()
    print(f"\nBITTI. Toplam sure: {(time.perf_counter()-t0)/60:.1f} dk -> {OUT_CSV}")

if __name__ == '__main__':
    main()
