"""
Consolidation sweep for the γ̂ statistic on Orbit5k.

At the paper's winning filtration (alpha H0+H1 ⊕ DTM k=10 concat), σ=0.001,
sweep two axes:

(a) K ∈ {50, 100, 200, 500} at α=1.75
    — tests whether γ̂/√K ranks K correctly (budget).

(b) α ∈ {0.5, 1.0, 1.5, 1.75} at K=200
    — tests whether γ̂ tracks radius-factor accuracy gradient
      (Table 2 shows ~6pp swing).

10-fold CV with γ̂ per fold; report mean ± std for both acc and γ̂.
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

SIGMA = 0.001
C_GRID = [0.01, 0.1, 1, 10, 100, 1000]
N_FOLDS = 10
SEED = 42
N_CLASSES = 5


def log(m):
    print(m, flush=True)


# Reused from the reproduction script
def wlk_gram(X, Y=None, sigma=SIGMA):
    if Y is None:
        Y = X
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


def run_fold(fi, tri, tei, dgms_a, dgms_d, labels, L_a, L_d, K, shrink):
    trl, tel = labels[tri], labels[tei]
    tr_a = [dgms_a[i] for i in tri]; te_a = [dgms_a[i] for i in tei]
    tr_d = [dgms_d[i] for i in tri]; te_d = [dgms_d[i] for i in tei]

    dbc_a = [[tr_a[j] for j in range(len(tri)) if trl[j] == c]
             for c in range(N_CLASSES)]
    dbc_d = [[tr_d[j] for j in range(len(tri)) if trl[j] == c]
             for c in range(N_CLASSES)]

    emb_a = build_emb(dbc_a, K, L_a, shrink, tr_a)
    emb_d = build_emb(dbc_d, K, L_d, shrink, tr_d)

    Xtr = np.hstack([emb_a.embed_dataset(tr_a), emb_d.embed_dataset(tr_d)])
    Xte = np.hstack([emb_a.embed_dataset(te_a), emb_d.embed_dataset(te_d)])
    K_dim = Xtr.shape[1]

    G_tr = wlk_gram(Xtr)
    G_te = wlk_gram(Xte, Xtr)

    gamma = unbiased_gamma(G_tr, trl)

    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=fi)
    best_c, best_inner = C_GRID[0], 0.0
    for C in C_GRID:
        accs_in = []
        for itri, itei in inner.split(G_tr, trl):
            svm = SVC(kernel='precomputed', C=C)
            svm.fit(G_tr[np.ix_(itri, itri)], trl[itri])
            accs_in.append(svm.score(G_tr[np.ix_(itei, itri)], trl[itei]))
        if np.mean(accs_in) > best_inner:
            best_inner = np.mean(accs_in); best_c = C

    svm = SVC(kernel='precomputed', C=best_c).fit(G_tr, trl)
    return fi, svm.score(G_te, tel), svm.score(G_tr, trl), best_c, gamma, K_dim


def run_config(K, shrink, dgms_a, dgms_d, labels, L_a, L_d, folds):
    """Run one (K, shrink) config across all folds; return aggregated stats."""
    fold_results = Parallel(n_jobs=-1, verbose=0)(
        delayed(run_fold)(fi, tri, tei, dgms_a, dgms_d, labels, L_a, L_d,
                          K, shrink)
        for fi, (tri, tei) in enumerate(folds)
    )
    test_accs  = np.array([r[1] for r in fold_results]) * 100
    train_accs = np.array([r[2] for r in fold_results]) * 100
    gammas     = np.array([r[4] for r in fold_results])
    K_dim      = fold_results[0][5]
    return {
        'K': K, 'shrink': shrink, 'K_dim': K_dim,
        'acc_mean': test_accs.mean(), 'acc_std': test_accs.std(),
        'train_mean': train_accs.mean(),
        'gamma_mean': gammas.mean(), 'gamma_std': gammas.std(),
        'gamma_over_sqrtK': gammas.mean() / np.sqrt(K_dim),
    }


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

    # (a) K sweep at α=1.75
    K_sweep = [
        (50,  1.75), (100, 1.75), (200, 1.75), (500, 1.75),
    ]
    # (b) α sweep at K=200 (α=1.75 overlaps — reuse from (a))
    alpha_sweep = [
        (200, 0.5), (200, 1.0), (200, 1.5),  # 1.75 from K sweep
    ]

    all_configs = K_sweep + alpha_sweep
    log(f'\nRunning {len(all_configs)} configs, {N_FOLDS}-fold each (parallel) …')
    results = []
    for i, (K, shrink) in enumerate(all_configs, 1):
        ts = time.time()
        r = run_config(K, shrink, dgms_a, dgms_d, labels, L_a, L_d, folds)
        dt = time.time() - ts
        log(f'  [{i}/{len(all_configs)}] K={K:<4d} α={shrink:<5.2f}  '
            f'acc={r["acc_mean"]:.2f}±{r["acc_std"]:.2f}  '
            f'γ̂={r["gamma_mean"]:.4f}±{r["gamma_std"]:.4f}  '
            f'γ̂/√K={r["gamma_over_sqrtK"]:.5f}  ({dt:.0f}s)')
        results.append(r)

    # Save
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / 'orbit5k_gamma_consolidate.csv'
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['K', 'shrink', 'K_dim', 'acc_mean', 'acc_std',
                    'train_mean', 'gamma_mean', 'gamma_std', 'gamma_over_sqrtK'])
        for r in results:
            w.writerow([r['K'], r['shrink'], r['K_dim'], r['acc_mean'],
                        r['acc_std'], r['train_mean'], r['gamma_mean'],
                        r['gamma_std'], r['gamma_over_sqrtK']])
    log(f'\nSaved → {out}')

    # Summary tables
    log('\n── K sweep (α=1.75) ──')
    log(f'  {"K":>4s}  {"acc":>14s}  {"γ̂":>18s}  {"γ̂/√K":>10s}')
    for r in results:
        if r['shrink'] == 1.75:
            log(f"  {r['K']:>4d}  {r['acc_mean']:>6.2f}±{r['acc_std']:<5.2f}  "
                f"{r['gamma_mean']:>8.4f}±{r['gamma_std']:<7.4f}  "
                f"{r['gamma_over_sqrtK']:>10.5f}")

    log('\n── α sweep (K=200) ──')
    log(f'  {"α":>5s}  {"acc":>14s}  {"γ̂":>18s}  {"γ̂/√K":>10s}')
    alpha_rows = [r for r in results if r['K'] == 200]
    alpha_rows.sort(key=lambda r: r['shrink'])
    for r in alpha_rows:
        log(f"  {r['shrink']:>5.2f}  {r['acc_mean']:>6.2f}±{r['acc_std']:<5.2f}  "
            f"{r['gamma_mean']:>8.4f}±{r['gamma_std']:<7.4f}  "
            f"{r['gamma_over_sqrtK']:>10.5f}")

    # Spearman ranks within each sweep
    from scipy.stats import spearmanr
    K_rows = [r for r in results if r['shrink'] == 1.75]
    K_rows.sort(key=lambda r: r['K'])
    K_accs = [r['acc_mean'] for r in K_rows]
    K_gammas = [r['gamma_mean'] for r in K_rows]
    K_ratios = [r['gamma_over_sqrtK'] for r in K_rows]
    log('\n── K-sweep rank correlations (n=4) ──')
    for name, vals in [('γ̂', K_gammas), ('γ̂/√K', K_ratios)]:
        r, p = spearmanr(vals, K_accs)
        log(f'  {name:<8s} vs acc: r={r:+.3f}  p={p:.3f}')

    a_accs = [r['acc_mean'] for r in alpha_rows]
    a_gammas = [r['gamma_mean'] for r in alpha_rows]
    a_ratios = [r['gamma_over_sqrtK'] for r in alpha_rows]
    log('\n── α-sweep rank correlations (n=4) ──')
    for name, vals in [('γ̂', a_gammas), ('γ̂/√K', a_ratios)]:
        r, p = spearmanr(vals, a_accs)
        log(f'  {name:<8s} vs acc: r={r:+.3f}  p={p:.3f}')

    log(f'\nTotal: {(time.time()-t0)/60:.1f} min')


if __name__ == '__main__':
    main()
