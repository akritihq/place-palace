"""
Orbit5k filtration sweep — ranks configs by γ̂/√K at the headline setting
(K=200 per filtration, α=1.75, σ=10⁻³, class-aware FPS, 10-fold stratified CV).

Each configuration (single filtration or alpha⊕X concat) is evaluated once.
Per-fold artefacts are cached so SVM-WLK, SVM-RBF, and nearest-centroid
can be run later without recomputing embeddings:

  data/cache/orbit5k_diagrams_<filt>_top50.pkl
  results/orbit5k_filt_sweep/<config>/fold{i}.npz
      X_tr, X_te, y_tr, y_te, tr_idx, te_idx
      positions_0, radii_0, weights_0, L_0, tau_0
      (positions_1, radii_1, weights_1, L_1, tau_1)  # concats only
      sigma, K_dim, gamma_hat
  results/orbit5k_filt_sweep/<config>/svm_wlk.csv
  results/orbit5k_filt_sweep/summary.csv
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
from utils.persistence import (
    _alpha_persistence, _density_persistence, _kde_persistence,
    _knn_persistence, _eccentricity_persistence,
)

CACHE_DIR = Path('data/cache')
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_ROOT = Path('results/orbit5k_filt_sweep')
OUT_ROOT.mkdir(parents=True, exist_ok=True)

K_PER_FILT = 200
SHRINK = 1.75
SIGMA = 0.001
C_GRID = [0.01, 0.1, 1, 10, 100, 1000]
N_FOLDS = 10
SEED = 42
N_CLASSES = 5
TOP_K = 50


def log(m):
    print(m, flush=True)


# ── Diagram builders (return top-50 by persistence) ─────────────────────

def _top50(all_pts):
    if len(all_pts) == 0:
        return np.zeros((0, 2))
    if all_pts[:, 0].min() < 0:
        shift = -all_pts[:, 0].min() + 0.01
        all_pts = all_pts + shift
    all_pts = all_pts[all_pts[:, 1] > all_pts[:, 0]]
    if len(all_pts) > TOP_K:
        pers = all_pts[:, 1] - all_pts[:, 0]
        all_pts = all_pts[np.argsort(pers)[::-1][:TOP_K]]
    return all_pts


def _stack_H01(dgms):
    parts = [d for d in dgms if len(d) > 0]
    if not parts:
        return np.zeros((0, 2))
    return np.vstack(parts)


def build_alpha(pts):
    return _top50(_stack_H01(_alpha_persistence(pts, max_dim=1)))


def build_density_k(k):
    def _f(pts):
        return _top50(_stack_H01(_density_persistence(pts, max_dim=1, k=k)))
    return _f


def build_knn_k(k):
    def _f(pts):
        return _top50(_stack_H01(_knn_persistence(pts, max_dim=1, k=k)))
    return _f


def build_kde(pts):
    return _top50(_stack_H01(_kde_persistence(pts, max_dim=1)))


def build_eccentricity(pts):
    return _top50(_stack_H01(_eccentricity_persistence(pts, max_dim=1)))


FILT_BUILDERS = {
    'alpha':         (build_alpha,         'orbit5k_diagrams_dim1_top50.pkl'),
    'density_k5':    (build_density_k(5),  'orbit5k_density_k5_top50.pkl'),
    'density_k10':   (build_density_k(10), 'orbit5k_density_k10_H01_top50.pkl'),
    'density_k30':   (build_density_k(30), 'orbit5k_density_k30_top50.pkl'),
    'knn_k10':       (build_knn_k(10),     'orbit5k_knn_k10_top50.pkl'),
    'kde':           (build_kde,           'orbit5k_kde_top50.pkl'),
    'eccentricity':  (build_eccentricity,  'orbit5k_eccentricity_top50.pkl'),
}


def build_or_load(filt_name, pcs):
    builder, cache_name = FILT_BUILDERS[filt_name]
    cache_path = CACHE_DIR / cache_name
    if cache_path.exists():
        with open(cache_path, 'rb') as f:
            dgms = pickle.load(f)
        log(f'  cached: {filt_name} ({len(dgms)} diagrams)')
        return dgms
    log(f'  building {filt_name} (n_jobs=-1) …')
    t0 = time.time()
    dgms = Parallel(n_jobs=-1, verbose=2)(
        delayed(builder)(pts) for pts in pcs
    )
    with open(cache_path, 'wb') as f:
        pickle.dump(dgms, f)
    log(f'  built {filt_name} in {time.time()-t0:.1f}s, '
        f'avg {np.mean([len(d) for d in dgms]):.1f} pts/diagram')
    return dgms


# ── WLK gram and γ̂ ─────────────────────────────────────────────────────

def wlk_gram(X, Y=None, sigma=SIGMA):
    if Y is None:
        Y = X
    inv2s2 = 1.0 / (2 * sigma ** 2)
    G = np.zeros((X.shape[0], Y.shape[0]))
    for k in range(X.shape[1]):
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


# ── Embedding construction (one filtration) ─────────────────────────────

def build_emb(dbc, L, tr_dgms, K=K_PER_FILT, shrink=SHRINK, seed=SEED):
    emb = init_nonuniform_from_data(dbc, K=K, L=L, n_diagram=1, seed=seed)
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
    return emb, tau


def compute_L(dgms_list):
    """Max death across non-empty diagrams, with 10% headroom."""
    maxd = max(d[:, 1].max() for d in dgms_list if len(d) > 0)
    return float(maxd * 1.1)


# ── Per-fold work ───────────────────────────────────────────────────────

def run_fold(fi, tri, tei, filt_names, dgms_per_filt, L_per_filt, labels,
             out_dir):
    trl, tel = labels[tri], labels[tei]

    X_tr_parts, X_te_parts = [], []
    landmark_info = {}
    for slot, filt in enumerate(filt_names):
        dgms = dgms_per_filt[filt]
        L = L_per_filt[filt]
        tr_d = [dgms[i] for i in tri]
        te_d = [dgms[i] for i in tei]
        dbc = [[tr_d[j] for j in range(len(tri)) if trl[j] == c]
               for c in range(N_CLASSES)]
        emb, tau = build_emb(dbc, L, tr_d)
        X_tr_parts.append(emb.embed_dataset(tr_d))
        X_te_parts.append(emb.embed_dataset(te_d))
        landmark_info[f'positions_{slot}'] = emb.positions
        landmark_info[f'radii_{slot}']     = emb.radii
        landmark_info[f'weights_{slot}']   = emb.weights
        landmark_info[f'L_{slot}']         = L
        landmark_info[f'tau_{slot}']       = tau
        landmark_info[f'filt_{slot}']      = filt

    X_tr = np.hstack(X_tr_parts)
    X_te = np.hstack(X_te_parts)
    K_dim = X_tr.shape[1]

    G_tr = wlk_gram(X_tr)
    G_te = wlk_gram(X_te, X_tr)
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
    test_acc = svm.score(G_te, tel)
    train_acc = svm.score(G_tr, trl)

    np.savez(
        out_dir / f'fold{fi}.npz',
        X_tr=X_tr, X_te=X_te,
        y_tr=trl, y_te=tel,
        tr_idx=tri, te_idx=tei,
        sigma=SIGMA, K_dim=K_dim,
        gamma_hat=gamma,
        **landmark_info,
    )
    return fi, test_acc, train_acc, best_c, gamma, K_dim


def run_config(config_name, filt_names, dgms_per_filt, L_per_filt, labels,
               folds):
    out_dir = OUT_ROOT / config_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f'\n▶ Config: {config_name}  ({"+".join(filt_names)})')
    t0 = time.time()
    results = Parallel(n_jobs=-1, verbose=5)(
        delayed(run_fold)(fi, tri, tei, filt_names, dgms_per_filt,
                          L_per_filt, labels, out_dir)
        for fi, (tri, tei) in enumerate(folds)
    )
    results = sorted(results)
    test_accs = np.array([r[1] for r in results]) * 100
    train_accs = np.array([r[2] for r in results]) * 100
    gammas = np.array([r[4] for r in results])
    K_dim = results[0][5]
    mean_te, std_te = test_accs.mean(), test_accs.std()
    mean_tr = train_accs.mean()
    gamma_mean = gammas.mean(); gamma_std = gammas.std()
    gamma_over = gamma_mean / np.sqrt(K_dim)

    # Write per-fold CSV
    with open(out_dir / 'svm_wlk.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['fold', 'test_acc', 'train_acc', 'C', 'gamma_hat', 'K_dim'])
        for fi, te, tr, c, g, kd in results:
            w.writerow([fi, 100*te, 100*tr, c, g, kd])

    log(f'  test={mean_te:.2f}±{std_te:.2f}%  train={mean_tr:.2f}%  '
        f'γ̂={gamma_mean:.4f}±{gamma_std:.4f}  γ̂/√K={gamma_over:.5f}  '
        f'K={K_dim}  ({time.time()-t0:.0f}s)')

    return {
        'config': config_name,
        'filtrations': '+'.join(filt_names),
        'K_dim': K_dim,
        'test_mean': mean_te,
        'test_std': std_te,
        'train_mean': mean_tr,
        'gamma_mean': gamma_mean,
        'gamma_std': gamma_std,
        'gamma_over_sqrtK': gamma_over,
    }


# ── Main ────────────────────────────────────────────────────────────────

SINGLES = ['alpha', 'density_k5', 'density_k10', 'density_k30',
           'knn_k10', 'kde', 'eccentricity']
CONCATS = ['density_k5', 'density_k10', 'density_k30',
           'knn_k10', 'kde', 'eccentricity']


def main():
    t0 = time.time()
    log('Loading Orbit5k point clouds …')
    pcs, labels = load_orbit5k()
    labels = np.array(labels)
    log(f'  {len(pcs)} point clouds, {N_CLASSES} classes')

    log('\n── Building diagram caches ──')
    dgms_per_filt = {}
    for filt in SINGLES:
        dgms_per_filt[filt] = build_or_load(filt, pcs)

    L_per_filt = {filt: compute_L(dgms_per_filt[filt]) for filt in SINGLES}
    log('\n── Max-death L per filtration (×1.1 headroom) ──')
    for f, L in L_per_filt.items():
        log(f'  {f:<16s} L={L:.4f}')

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(skf.split(labels, labels))

    summary = []
    for filt in SINGLES:
        summary.append(run_config(
            f'single_{filt}', [filt], dgms_per_filt, L_per_filt, labels, folds,
        ))
    for filt in CONCATS:
        summary.append(run_config(
            f'concat_alpha+{filt}', ['alpha', filt], dgms_per_filt, L_per_filt,
            labels, folds,
        ))

    # Rank and save summary
    summary_sorted = sorted(summary, key=lambda r: -r['gamma_over_sqrtK'])
    summary_path = OUT_ROOT / 'summary.csv'
    with open(summary_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['config', 'filtrations', 'K_dim',
                    'test_mean', 'test_std', 'train_mean',
                    'gamma_mean', 'gamma_std', 'gamma_over_sqrtK'])
        for r in summary_sorted:
            w.writerow([r['config'], r['filtrations'], r['K_dim'],
                        f"{r['test_mean']:.2f}", f"{r['test_std']:.2f}",
                        f"{r['train_mean']:.2f}",
                        f"{r['gamma_mean']:.4f}", f"{r['gamma_std']:.4f}",
                        f"{r['gamma_over_sqrtK']:.5f}"])

    log('\n════════════════════════════════════════════════════')
    log('  RANKED BY γ̂/√K  (top = theory-preferred)')
    log('════════════════════════════════════════════════════')
    log(f"  {'config':<32s}  {'K':>4s}  {'γ̂/√K':>8s}  "
        f"{'γ̂':>7s}  {'test (%)':>14s}")
    for r in summary_sorted:
        log(f"  {r['config']:<32s}  {r['K_dim']:>4d}  "
            f"{r['gamma_over_sqrtK']:>8.5f}  {r['gamma_mean']:>7.4f}  "
            f"{r['test_mean']:>6.2f} ± {r['test_std']:>4.2f}")
    log(f'\nSummary → {summary_path}')
    log(f'Total: {(time.time()-t0)/60:.1f} min')


if __name__ == '__main__':
    main()
