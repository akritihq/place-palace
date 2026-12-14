"""
σ sweep on Orbit5k's best non-uniform configuration to test whether γ̂
tracks bandwidth (within-structure hyperparameter) like it tracks α.

Fixed: alpha H0+H1 ⊕ DTM k=10 concat, class-aware FPS, K=200 per
filtration, α=1.75, 10-fold CV, seed=42.
Vary: σ ∈ {10⁻⁴, 3×10⁻⁴, 10⁻³, 3×10⁻³, 10⁻²}  (headline uses 10⁻³).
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
from sklearn.svm import SVC

from embedding.nonuniform import init_nonuniform_from_data
from utils.datasets import load_orbit5k

CACHE_DIR = Path('data/cache')
RESULTS_DIR = Path('results')

K = 200
SHRINK = 1.75
C_GRID = [0.01, 0.1, 1, 10, 100, 1000]
N_FOLDS = 10
SEED = 42
N_CLASSES = 5

SIGMA_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]


def log(m):
    print(m, flush=True)


def wlk_gram(X, Y, sigma):
    inv2s2 = 1.0 / (2 * sigma ** 2)
    K_dim = X.shape[1]
    G = np.zeros((X.shape[0], Y.shape[0]))
    for k in range(K_dim):
        d = X[:, k:k+1] - Y[:, k:k+1].T
        G += np.exp(-d ** 2 * inv2s2)
    return G


def unbiased_gamma(G, labels):
    classes = np.unique(labels)
    diag_G = np.diag(G)
    min_mmd = np.inf
    for i, c in enumerate(classes):
        idx_c = np.where(labels == c)[0]
        n_c = len(idx_c)
        sum_cc = G[np.ix_(idx_c, idx_c)].sum() - diag_G[idx_c].sum()
        Kcc_u = sum_cc / (n_c * (n_c - 1))
        for c2 in classes[i+1:]:
            idx_c2 = np.where(labels == c2)[0]
            n_c2 = len(idx_c2)
            sum_c2c2 = G[np.ix_(idx_c2, idx_c2)].sum() - diag_G[idx_c2].sum()
            Kc2c2_u = sum_c2c2 / (n_c2 * (n_c2 - 1))
            Kcc2 = G[np.ix_(idx_c, idx_c2)].mean()
            mmd2 = Kcc_u - 2*Kcc2 + Kc2c2_u
            mmd = np.sqrt(max(mmd2, 0.0))
            if mmd < min_mmd:
                min_mmd = mmd
    return 0.5 * min_mmd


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


def run_fold(fi, tri, tei, dgms_a, dgms_d, labels, L_a, L_d):
    """Build embeddings once, return training embedding + test embedding for σ sweep."""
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

    results = {}
    for sigma in SIGMA_GRID:
        G_tr = wlk_gram(Xtr, Xtr, sigma)
        G_te = wlk_gram(Xte, Xtr, sigma)
        gamma = unbiased_gamma(G_tr, trl)

        # Inner CV for C
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=fi)
        best_c, best_inner = C_GRID[0], 0.0
        for C in C_GRID:
            accs = []
            for itri, itei in inner.split(G_tr, trl):
                svm = SVC(kernel='precomputed', C=C)
                svm.fit(G_tr[np.ix_(itri, itri)], trl[itri])
                accs.append(svm.score(G_tr[np.ix_(itei, itri)], trl[itei]))
            if np.mean(accs) > best_inner:
                best_inner = np.mean(accs); best_c = C

        svm = SVC(kernel='precomputed', C=best_c).fit(G_tr, trl)
        results[sigma] = (svm.score(G_te, tel), svm.score(G_tr, trl),
                          best_c, gamma)

    return fi, results, Xtr.shape[1]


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

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(skf.split(labels, labels))

    log(f'\nRunning {N_FOLDS}-fold CV × {len(SIGMA_GRID)} σ values '
        f'(parallel across folds) …')
    fold_results = Parallel(n_jobs=-1, verbose=10)(
        delayed(run_fold)(fi, tri, tei, dgms_a, dgms_d, labels, L_a, L_d)
        for fi, (tri, tei) in enumerate(folds)
    )

    # Aggregate per σ
    K_dim = fold_results[0][2]
    per_sigma = {s: {'test': [], 'train': [], 'C': [], 'gamma': []}
                 for s in SIGMA_GRID}
    for fi, res, _ in sorted(fold_results):
        for s in SIGMA_GRID:
            te, tr, c, g = res[s]
            per_sigma[s]['test'].append(te * 100)
            per_sigma[s]['train'].append(tr * 100)
            per_sigma[s]['C'].append(c)
            per_sigma[s]['gamma'].append(g)

    log(f'\n── σ sweep (K_dim={K_dim}) ──')
    log(f'  {"σ":>10s}  {"acc":>14s}  {"γ̂":>20s}  {"γ̂/√K":>10s}')
    rows = []
    for s in SIGMA_GRID:
        tev = np.array(per_sigma[s]['test'])
        trv = np.array(per_sigma[s]['train'])
        gms = np.array(per_sigma[s]['gamma'])
        Cs = per_sigma[s]['C']
        log(f"  {s:>10.1e}  {tev.mean():>6.2f}±{tev.std():<5.2f}  "
            f"{gms.mean():>8.4f}±{gms.std():<7.4f}  "
            f"{gms.mean()/np.sqrt(K_dim):>10.5f}   "
            f"train={trv.mean():.2f}   C={np.median(Cs)}")
        rows.append({
            'sigma': s, 'K_dim': K_dim,
            'acc_mean': tev.mean(), 'acc_std': tev.std(),
            'train_mean': trv.mean(), 'gap': trv.mean() - tev.mean(),
            'gamma_mean': gms.mean(), 'gamma_std': gms.std(),
            'gamma_over_sqrtK': gms.mean() / np.sqrt(K_dim),
            'C_median': np.median(Cs),
        })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / 'orbit5k_gamma_sigma_sweep.csv'
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['sigma', 'K_dim', 'acc_mean',
                                          'acc_std', 'train_mean', 'gap',
                                          'gamma_mean', 'gamma_std',
                                          'gamma_over_sqrtK', 'C_median'])
        w.writeheader()
        w.writerows(rows)
    log(f'\nSaved → {out}')

    from scipy.stats import spearmanr
    sigmas = [r['sigma'] for r in rows]
    accs = [r['acc_mean'] for r in rows]
    gms = [r['gamma_mean'] for r in rows]
    gsk = [r['gamma_over_sqrtK'] for r in rows]

    log(f'\n── Spearman (n={len(rows)} σ values) ──')
    for name, vals in [('γ̂', gms), ('γ̂/√K', gsk)]:
        r, p = spearmanr(vals, accs)
        log(f'  {name:<8s} vs acc: r={r:+.3f}  p={p:.3f}')

    log(f'\nTotal: {(time.time()-t0)/60:.1f} min')


if __name__ == '__main__':
    main()
