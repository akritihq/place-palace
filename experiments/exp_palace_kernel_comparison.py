"""
Kernel comparison on Orbit5k's best non-uniform config.

Fixed: alpha H0+H1 ⊕ DTM k=10 concat, class-aware FPS, K=200 per filtration,
α=1.75, 10-fold stratified CV, seed=42.

Vary: the SVM kernel used on the resulting embedding.
  1. WLK    (paper's additive: Σ_k exp(-(Φ_k(A)-Φ_k(B))²/2σ²))  — baseline
  2. RBF    (joint Gaussian:  exp(-||Φ(A)-Φ(B)||²/2σ²))
  3. Linear (Φ(A)·Φ(B) equivalently LinearSVC on X)
For each kernel, bandwidth σ is quantile-tuned per-kernel (q ∈ {0.25, 0.5,
0.75}); C is tuned by inner 3-fold CV.
"""
import sys; sys.path.insert(0, '.')
import numpy as np
import pickle
import time
import csv
from pathlib import Path
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC, LinearSVC

from embedding.nonuniform import init_nonuniform_from_data
from utils.datasets import load_orbit5k

CACHE_DIR = Path('data/cache')
RESULTS_DIR = Path('results')

# Fixed: paper's winning non-uniform config
K = 200
SHRINK = 1.75
C_GRID = [0.01, 0.1, 1, 10, 100, 1000]
N_FOLDS = 10
SEED = 42
N_CLASSES = 5

# Kernels to compare
KERNELS = ['wlk', 'rbf', 'linear']
WLK_SIGMA_FIXED = 1e-3                    # paper's fixed σ for WLK
RBF_Q_GRID = [0.25, 0.5, 0.75]           # bandwidth quantiles for RBF


def log(m):
    print(m, flush=True)


def build_emb(dbc, K, L, shrink, tr_dgms):
    emb = init_nonuniform_from_data(dbc, K=K, L=L, n_diagram=1, seed=SEED)
    D = cdist(emb.positions, emb.positions, metric='chebyshev')
    np.fill_diagonal(D, np.inf)
    nn = D.min(axis=1)
    pers = []
    for d in tr_dgms:
        if len(d):
            pers.extend((d[:, 1] - d[:, 0]) / 2.0)
    tau = float(np.median(pers)) if pers else 0.01
    emb.radii = np.clip(shrink * nn, tau / 2.0, 4.0 * tau)
    # clearance cap r_k <= d_B(p_k, Delta) of eq:config_def, as in init_nonuniform_from_data;
    # missing until 2026-12-11, so earlier Orbit5k runs of this script used uncapped radii
    emb.radii = np.minimum(emb.radii, np.maximum((emb.positions[:, 1] - emb.positions[:, 0]) / 2.0, 0.0))
    return emb


# ── Kernel grams ────────────────────────────────────────────────────────

def wlk_gram(X, Y, sigma):
    """Additive WLK: sum over coords of exp(-diff²/2σ²)."""
    inv2s2 = 1.0 / (2 * sigma ** 2)
    K_dim = X.shape[1]
    G = np.zeros((X.shape[0], Y.shape[0]))
    for k in range(K_dim):
        d = X[:, k:k+1] - Y[:, k:k+1].T
        G += np.exp(-d ** 2 * inv2s2)
    return G


def rbf_gram(X, Y, sigma):
    """Joint RBF: exp(-||x-y||²/2σ²)."""
    inv2s2 = 1.0 / (2 * sigma ** 2)
    sq_x = np.sum(X ** 2, axis=1, keepdims=True)
    sq_y = np.sum(Y ** 2, axis=1, keepdims=True)
    D2 = sq_x + sq_y.T - 2 * X @ Y.T
    D2 = np.maximum(D2, 0.0)
    return np.exp(-D2 * inv2s2)


def l2_sigma_quantile(X, q, rng):
    """σ from quantile of pairwise L2 distances (sampled)."""
    n = X.shape[0]
    idx = rng.choice(n, size=min(n, 1000), replace=False)
    Xs = X[idx]
    sq = np.sum(Xs ** 2, axis=1)
    D2 = sq[:, None] + sq[None, :] - 2 * Xs @ Xs.T
    iu = np.triu_indices(len(Xs), k=1)
    d2 = D2[iu]
    d2 = d2[d2 > 0]
    return float(np.sqrt(np.quantile(d2, q))) if len(d2) else 1e-6


# ── Inner CV for best (C[, σ]) ───────────────────────────────────────────

def tune_svm_precomputed(Gtr_fn, trl, sigmas=None, inner_seed=0):
    """Inner 3-fold CV over (C, [σ if sigmas given]). Gtr_fn(σ) returns training gram."""
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=inner_seed)
    best = (None, None, -1)
    sigma_grid = sigmas if sigmas is not None else [None]
    for sigma in sigma_grid:
        G = Gtr_fn(sigma)
        for C in C_GRID:
            accs = []
            for itri, itei in inner.split(G, trl):
                svm = SVC(kernel='precomputed', C=C)
                svm.fit(G[np.ix_(itri, itri)], trl[itri])
                accs.append(svm.score(G[np.ix_(itei, itri)], trl[itei]))
            m = np.mean(accs)
            if m > best[2]:
                best = (C, sigma, m)
    return best


def tune_svm_linear(X_tr, trl, inner_seed=0):
    """Inner 3-fold CV for LinearSVC (solves the linear SVM without gram)."""
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=inner_seed)
    best = (None, -1)
    for C in C_GRID:
        accs = []
        for itri, itei in inner.split(X_tr, trl):
            svm = LinearSVC(C=C, max_iter=5000, dual='auto')
            svm.fit(X_tr[itri], trl[itri])
            accs.append(svm.score(X_tr[itei], trl[itei]))
        m = np.mean(accs)
        if m > best[1]:
            best = (C, m)
    return best


# ── Per-fold runner (one fold, all kernels) ──────────────────────────────

def run_fold(fi, tri, tei, dgms_a, dgms_d, labels, L_a, L_d):
    trl, tel = labels[tri], labels[tei]
    tr_a = [dgms_a[i] for i in tri]; te_a = [dgms_a[i] for i in tei]
    tr_d = [dgms_d[i] for i in tri]; te_d = [dgms_d[i] for i in tei]

    dbc_a = [[tr_a[j] for j in range(len(tri)) if trl[j] == c]
             for c in range(N_CLASSES)]
    dbc_d = [[tr_d[j] for j in range(len(tri)) if trl[j] == c]
             for c in range(N_CLASSES)]

    emb_a = build_emb(dbc_a, K, L_a, SHRINK, tr_a)
    emb_d = build_emb(dbc_d, K, L_d, SHRINK, tr_d)

    Xtr = np.hstack([emb_a.embed_dataset(tr_a), emb_d.embed_dataset(tr_d)])
    Xte = np.hstack([emb_a.embed_dataset(te_a), emb_d.embed_dataset(te_d)])

    rng = np.random.default_rng(fi)
    out = {}

    # WLK with fixed σ=1e-3 (paper config)
    G_tr = wlk_gram(Xtr, Xtr, WLK_SIGMA_FIXED)
    G_te = wlk_gram(Xte, Xtr, WLK_SIGMA_FIXED)
    best_c, _, _ = tune_svm_precomputed(lambda _: G_tr, trl, sigmas=None, inner_seed=fi)
    svm = SVC(kernel='precomputed', C=best_c).fit(G_tr, trl)
    out['wlk'] = (svm.score(G_te, tel), svm.score(G_tr, trl), best_c, WLK_SIGMA_FIXED)

    # RBF with σ tuned via quantile
    rbf_sigmas = [l2_sigma_quantile(Xtr, q, rng) for q in RBF_Q_GRID]
    # Pre-compute training grams for each σ
    G_tr_by_s = {s: rbf_gram(Xtr, Xtr, s) for s in rbf_sigmas}
    best_c, best_s, _ = tune_svm_precomputed(lambda s: G_tr_by_s[s], trl,
                                             sigmas=rbf_sigmas, inner_seed=fi)
    G_te = rbf_gram(Xte, Xtr, best_s)
    svm = SVC(kernel='precomputed', C=best_c).fit(G_tr_by_s[best_s], trl)
    out['rbf'] = (svm.score(G_te, tel),
                  svm.score(G_tr_by_s[best_s], trl), best_c, best_s)

    # Linear SVM on raw embedding
    best_c_lin, _ = tune_svm_linear(Xtr, trl, inner_seed=fi)
    svm = LinearSVC(C=best_c_lin, max_iter=5000, dual='auto').fit(Xtr, trl)
    out['linear'] = (svm.score(Xte, tel), svm.score(Xtr, trl), best_c_lin, None)

    return fi, out, Xtr.shape[1]


def main():
    t0 = time.time()
    log('Loading Orbit5k and cached filtrations …')
    _, labels = load_orbit5k()
    labels = np.array(labels)
    with open(CACHE_DIR / 'orbit5k_diagrams_dim1_top50.pkl', 'rb') as f:
        dgms_a = pickle.load(f)
    with open(CACHE_DIR / 'orbit5k_density_k10_H01_top50.pkl', 'rb') as f:
        dgms_d = pickle.load(f)
    L_a = max(d[:, 1].max() for d in dgms_a if len(d) > 0) * 1.1
    L_d = max(d[:, 1].max() for d in dgms_d if len(d) > 0) * 1.1
    log(f'  L_alpha={L_a:.4f}, L_dens={L_d:.4f}')

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(skf.split(labels, labels))

    log(f'\nRunning {N_FOLDS}-fold CV × {len(KERNELS)} kernels '
        f'(parallel across folds) …')
    results = Parallel(n_jobs=-1, verbose=10)(
        delayed(run_fold)(fi, tri, tei, dgms_a, dgms_d, labels, L_a, L_d)
        for fi, (tri, tei) in enumerate(folds)
    )

    # Aggregate by kernel
    K_dim = results[0][2]
    per_kernel = {k: {'test': [], 'train': [], 'C': [], 'sigma': []} for k in KERNELS}
    for fi, out, _ in sorted(results):
        for k in KERNELS:
            te, tr, c, s = out[k]
            per_kernel[k]['test'].append(te * 100)
            per_kernel[k]['train'].append(tr * 100)
            per_kernel[k]['C'].append(c)
            per_kernel[k]['sigma'].append(s)

    log('\n── Per-kernel summary (K_dim={}) ──'.format(K_dim))
    rows = []
    for k in KERNELS:
        tev = np.array(per_kernel[k]['test'])
        trv = np.array(per_kernel[k]['train'])
        sigmas = per_kernel[k]['sigma']
        Cs = per_kernel[k]['C']
        s_str = ('—' if all(s is None for s in sigmas)
                 else f'{np.mean([s for s in sigmas if s is not None]):.5f}')
        C_median = np.median(Cs)
        log(f"  {k:<7s}  test={tev.mean():.2f}±{tev.std():.2f}%   "
            f"train={trv.mean():.2f}%   gap={trv.mean()-tev.mean():.2f}   "
            f"σ_mean={s_str}   C_median={C_median}")
        rows.append({
            'kernel': k, 'K_dim': K_dim,
            'acc_mean': tev.mean(), 'acc_std': tev.std(),
            'train_mean': trv.mean(),
            'gap': trv.mean() - tev.mean(),
            'sigma_str': s_str, 'C_median': C_median,
        })

    # Save
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / 'orbit5k_kernel_comparison_nonuniform.csv'
    with open(out_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['kernel', 'K_dim', 'acc_mean',
                                          'acc_std', 'train_mean', 'gap',
                                          'sigma_str', 'C_median'])
        w.writeheader()
        w.writerows(rows)
    log(f'\nSaved → {out_path}')
    log(f'Total: {(time.time()-t0)/60:.1f} min')


if __name__ == '__main__':
    main()
