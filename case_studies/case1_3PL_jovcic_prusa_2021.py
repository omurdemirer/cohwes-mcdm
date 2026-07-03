# -*- coding: utf-8 -*-
"""Case 1: 3PL provider selection (Jovcic & Prusa, 2021).
Verifies that COHWES and benchmark methods reproduce the published ARAS ranking."""
import sys, io
sys.path.insert(0, '../code')
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from cohwes_core import (benchmark_ranks, aras_rank, cohwes_scores, ranks_from_scores,
                          lambda_adaptive, weights_entropy, weights_critic)

alts = ['3PL-1', '3PL-2', '3PL-3', '3PL-4', '3PL-5']
# C1 Price (cost), C2 Delivery (%), C3 QoS (1-10), C4 Coverage (%), C5 Flexibility (1-10)
X = np.array([
    [0.95, 99.98,  9, 88,  9],
    [0.92, 99.95, 10, 92, 10],
    [0.99, 99.90, 10, 75,  9],
    [0.90, 98.98,  8, 85,  8],
    [1.20, 99.97,  8, 95, 10],
], float)
types = np.array([-1, 1, 1, 1, 1])
w_hybrid = np.array([0.2983, 0.0828, 0.2486, 0.1947, 0.1755])  # entropy-CRITIC hybrid weights (source study)

def show(name, ranks):
    order = sorted(range(5), key=lambda i: ranks[i])
    seq = ' > '.join(alts[i] for i in order)
    print(f"{name:14} ranks={[int(r) for r in ranks]}  ->  {seq}")

print("=== VERIFICATION: ARAS (hybrid weights) ===")
show('ARAS', aras_rank(X, w_hybrid, types))
print("Expected (source study): 3PL-2 > 3PL-1 > 3PL-3 > 3PL-4 > 3PL-5")
print()
print("=== All benchmark methods (hybrid weights) ===")
for nm, r in benchmark_ranks(X, w_hybrid, types).items():
    show(nm, r)
print()
print("=== COHWES variants (hybrid weights) ===")
lam_a = lambda_adaptive(X)
print("COHWES-A lambda_j =", np.round(lam_a, 3), " (C1..C5)")
show('COHWES lam=1', ranks_from_scores(cohwes_scores(X, w_hybrid, types, 1.0), True))
show('COHWES lam=0', ranks_from_scores(cohwes_scores(X, w_hybrid, types, 0.0), True))
show('COHWES-S0.5', ranks_from_scores(cohwes_scores(X, w_hybrid, types, 0.5), True))
show('COHWES-A', ranks_from_scores(cohwes_scores(X, w_hybrid, types, lam_a), True))
