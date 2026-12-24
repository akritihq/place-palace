"""Orbit5k landmark-budget sweep (tab:orbit_sweep, non-uniform block) with the clearance cap.

alpha H0+H1 (orbit5k_diagrams_dim1_top50.pkl), class-aware FPS, radii alpha * d_NN clipped to
[tau/2, 4 tau] and capped at d_B(p_k, Delta) (exp_orbit5k_push92.build_emb), equal weights,
LK-SVM at fixed sigma = 1e-2 with C by inner 3-fold CV; 10-fold CV over the seeds in
ORBIT_KSWEEP_SEEDS (default 42,43,44).  Train and test accuracy per fold.

Usage: ORBIT_KSWEEP_K=200 python experiments/exp_orbit5k_ksweep_capped.py
Writes results/orbit5k_ksweep_capped/ksweep_K<K>.csv (one row per seed x fold).
"""
import os, sys, csv, pickle, time
from pathlib import Path
sys.path.insert(0, '.'); sys.path.insert(0, 'experiments')
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from utils.datasets import load_orbit5k
import exp_orbit5k_push92 as p92

K = int(os.environ.get('ORBIT_KSWEEP_K', '200'))
ALPHA = float(os.environ.get('ORBIT_KSWEEP_ALPHA', '4.0'))
SEEDS = [int(s) for s in os.environ.get('ORBIT_KSWEEP_SEEDS', '42,43,44').split(',')]
CACHE = 'orbit5k_diagrams_dim1_top50.pkl'
OUT = Path('results/orbit5k_ksweep_capped'); OUT.mkdir(parents=True, exist_ok=True)


def main():
    _, labels = load_orbit5k(); labels = np.array(labels)
    dgms_all = {CACHE: pickle.load(open(p92.CACHE_DIR / CACHE, 'rb'))}
    rows = []
    for s in SEEDS:
        folds = list(StratifiedKFold(n_splits=p92.N_FOLDS, shuffle=True, random_state=s).split(labels, labels))
        t0 = time.time()
        res = Parallel(n_jobs=p92.N_JOBS)(delayed(p92.run_fold)(fi, tri, tei, [CACHE], dgms_all, labels, K, ALPHA)
                                          for fi, (tri, tei) in enumerate(folds))
        for fi, r in enumerate(res):
            rows.append({'K': K, 'alpha': ALPHA, 'seed': s, 'fold': fi, **r})
        te = np.mean([r['wlk_fix_te'] for r in res]); tr = np.mean([r['wlk_fix_tr'] for r in res])
        print(f'K={K} seed={s}: test {100*te:.2f} train {100*tr:.2f} ({time.time()-t0:.0f}s)', flush=True)
    with open(OUT / f'ksweep_K{K}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
