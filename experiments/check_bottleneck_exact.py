"""Check utils.bottleneck.bottleneck_exact (Hera) and the matching routine of
exp_noninterference_audit against brute force over all matchings, and measure how often
gudhi.bottleneck_distance disagrees.  Run: python experiments/check_bottleneck_exact.py
"""
import itertools, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gudhi
from utils.bottleneck import bottleneck_exact
from exp_noninterference_audit import bottleneck_distance_with_matching


def brute(A, B):
    """Min over bijections of the augmented diagrams (A + proj(B), B + proj(A))."""
    m, n = len(A), len(B)
    best = np.inf
    for perm in itertools.permutations(range(m + n)):
        cost = 0.0
        for i, j in enumerate(perm):
            if i < m and j < n:
                c = max(abs(A[i, 0] - B[j, 0]), abs(A[i, 1] - B[j, 1]))
            elif i < m:
                c = (A[i, 1] - A[i, 0]) / 2
            elif j < n:
                c = (B[j, 1] - B[j, 0]) / 2
            else:
                c = 0.0
            cost = max(cost, c)
            if cost >= best:
                break
        best = min(best, cost)
    return best


def rand_dgm(rng, k):
    b = rng.uniform(0, 1, k); d = b + rng.uniform(0, 1, k) * (1 - b)
    return np.c_[b, d]


def main():
    A = np.array([(0.0368, 0.4049), (0.1255, 0.132), (0.0452, 0.2186), (0.0379, 0.9377)])
    B = np.array([(0.2018, 0.6637), (0.567, 0.7713), (0.5334, 0.5686)])
    print(f"instance: brute {brute(A, B):.4f}  hera {bottleneck_exact(A, B):.4f}  "
          f"own {bottleneck_distance_with_matching(A, B)[0]:.4f}  gudhi {gudhi.bottleneck_distance(A, B):.4f}  "
          f"(gudhi {gudhi.__version__})")
    rng = np.random.default_rng(0)
    bad = dict(hera=0, own=0, gudhi=0); n = 0
    for _ in range(3000):
        m, k = rng.integers(0, 5, size=2)              # m + k <= 8 keeps brute force cheap
        A, B = rand_dgm(rng, m), rand_dgm(rng, k)
        x = brute(A, B); n += 1
        bad['hera'] += abs(bottleneck_exact(A, B) - x) > 1e-9
        bad['own'] += abs(bottleneck_distance_with_matching(A, B)[0] - x) > 1e-9
        bad['gudhi'] += abs(gudhi.bottleneck_distance(A, B) - x) > 1e-9
    print(f"{n} random pairs, sizes 0-4 each: wrong values  hera {bad['hera']}  own {bad['own']}  gudhi {bad['gudhi']}")
    # larger diagrams: Hera vs the independent matching routine
    worst = 0.0
    for _ in range(300):
        A, B = rand_dgm(rng, rng.integers(5, 60)), rand_dgm(rng, rng.integers(5, 60))
        worst = max(worst, abs(bottleneck_exact(A, B) - bottleneck_distance_with_matching(A, B)[0]))
    print(f"300 pairs, sizes 5-59: max |hera - own| = {worst:.2e}")
    assert bad['hera'] == 0 and bad['own'] == 0 and worst < 1e-9


if __name__ == '__main__':
    main()
