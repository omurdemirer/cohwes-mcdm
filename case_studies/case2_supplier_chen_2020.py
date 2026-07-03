# -*- coding: utf-8 -*-
"""Case 2: Building material supplier selection (Chen, 2020).
Applies COHWES and benchmark methods with the source study's entropy-AHP hybrid weights."""
import sys, io
sys.path.insert(0, '../code')
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from cohwes_core import cohwes_scores, ranks_from_scores, lambda_adaptive, benchmark_ranks

alts = ['A1', 'A2', 'A3', 'A4', 'A5']
# C1 Qualified rate (%), C2 Price (k$, cost), C3 Market share (%), C4 Capacity (kg),
# C5 New product rate (%), C6 Delivery time (days, cost), C7 On-time delivery (%)
X = np.array([
    [0.95, 36, 0.19, 53, 0.73, 11, 0.93],
    [0.98, 39, 0.17, 52, 0.75, 13, 0.89],
    [0.93, 33, 0.21, 57, 0.69, 11, 0.92],
    [0.91, 37, 0.23, 56, 0.77, 12, 0.87],
    [0.92, 35, 0.16, 51, 0.76, 10, 0.86],
], float)
types = np.array([1, -1, 1, 1, 1, -1, 1])
w_hybrid = np.array([0.2415, 0.1505, 0.1122, 0.1051, 0.1071, 0.0894, 0.1942])  # entropy-AHP hybrid weights (source study)

def show(name, ranks):
    order = sorted(range(5), key=lambda i: ranks[i])
    seq = ' > '.join(alts[i] for i in order)
    print(f"{name:10} ranks={[int(r) for r in ranks]}  ->  {seq}")

lam_a = lambda_adaptive(X)
print("COHWES-A lambda_j =", np.round(lam_a, 3), " (C1..C7)")
print("Expected COHWES-A ranking: A3 > A1 > A2 > A4 > A5")
show('COHWES-A', ranks_from_scores(cohwes_scores(X, w_hybrid, types, lam_a), True))
print()
print("=== All benchmark methods (hybrid weights) ===")
for nm, r in benchmark_ranks(X, w_hybrid, types).items():
    show(nm, r)
