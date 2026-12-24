"""Same-classifier comparison on Orbit5k: vectorization baselines through PALACE's classifier.

Every method sees the same diagrams (two-filtration baseline: alpha H0+H1 and DTM density k=10,
top-50 points per diagram), the same outer splits (StratifiedKFold(10, shuffle, random_state=seed)
for each seed), and the same classifier, exp_orbit5k_push92.evaluate_features: landmark-kernel SVM
at fixed sigma = 0.01 and with per-fold q-tuned sigma, C and q by inner 3-fold CV.  As a
classifier-neutral check, each method is also scored with an RBF-SVM on standardized features
(gamma and C by inner 3-fold CV), which favours no vectorization's scale.  Only the
vectorization changes, and every vectorization is fitted on the training fold alone:

  palace     FPS landmarks, K = 200 per filtration, alpha = 4.0, clearance cap (push92.build_emb)
  pi         persistence image, 20 x 20 per filtration, Gaussian bandwidth = median training
             persistence / 10, linear weight in persistence, range from the training fold
  pi_wide    the same with bandwidth = median training persistence / 2
  landscape  5 landscapes x 100 samples per filtration, sample range from the training fold

Usage: SAME_METHOD=pi SAME_SEED=42 python experiments/exp_orbit5k_same_classifier.py
Writes results/orbit5k_same_classifier/<method>_seed<seed>.csv (one row per fold).
"""
import os, sys, csv, pickle, time
from pathlib import Path
sys.path.insert(0, '.'); sys.path.insert(0, 'experiments')
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from utils.datasets import load_orbit5k
import exp_orbit5k_push92 as p92

METHOD = os.environ.get('SAME_METHOD', 'pi')
SEED = int(os.environ.get('SAME_SEED', '42'))
N_SUB = int(os.environ.get('SAME_SUBSAMPLE', '0'))          # >0: smoke test on a class-balanced subsample
CACHES = ['orbit5k_diagrams_dim1_top50.pkl', 'orbit5k_density_k10_H01_top50.pkl']
K, ALPHA = 200, 4.0
OUT = Path('results/orbit5k_same_classifier'); OUT.mkdir(parents=True, exist_ok=True)


def finite(d):
    d = np.asarray(d, float).reshape(-1, 2)
    return d[np.isfinite(d).all(1)]


def vectorize(method, tr_d, te_d, trl):
    """Fit on the training diagrams of one filtration, return (X_tr, X_te)."""
    if method == 'palace':
        dbc = [[tr_d[j] for j in range(len(tr_d)) if trl[j] == c] for c in range(p92.N_CLASSES)]
        emb = p92.build_emb(dbc, K, p92.compute_L(tr_d), ALPHA, tr_d)
        return emb.embed_dataset(tr_d), emb.embed_dataset(te_d)
    tr = [finite(d) for d in tr_d]; te = [finite(d) for d in te_d]
    allp = np.vstack([d for d in tr if len(d)])
    if method in ('pi', 'pi_wide'):
        from gudhi.representations import PersistenceImage
        pers = allp[:, 1] - allp[:, 0]
        bw = float(np.median(pers)) / (10.0 if method == 'pi' else 2.0)
        rng = [float(allp[:, 0].min()), float(allp[:, 0].max()), 0.0, float(pers.max())]
        v = PersistenceImage(bandwidth=bw, weight=lambda x: x[1], resolution=[20, 20], im_range=rng)
    elif method == 'landscape':
        from gudhi.representations import Landscape
        v = Landscape(num_landscapes=5, resolution=100,
                      sample_range=[float(allp[:, 0].min()), float(allp[:, 1].max())])
    else:
        raise ValueError(method)
    pad = lambda ds: [d if len(d) else np.zeros((1, 2)) for d in ds]   # gudhi needs a nonempty array
    v.fit(pad(tr))
    return v.transform(pad(tr)), v.transform(pad(te))


def one_fold(fi, tri, tei, dgms_all, labels):
    trl, tel = labels[tri], labels[tei]
    parts_tr, parts_te = [], []
    for c in CACHES:
        Xa, Xb = vectorize(METHOD, [dgms_all[c][i] for i in tri], [dgms_all[c][i] for i in tei], trl)
        parts_tr.append(Xa); parts_te.append(Xb)
    X_tr, X_te = np.hstack(parts_tr), np.hstack(parts_te)
    r = p92.evaluate_features(fi, X_tr, X_te, trl, tel)
    r['dim'] = X_tr.shape[1]
    r['rbf_te'], r['rbf_tr'] = rbf_svm(fi, X_tr, X_te, trl, tel)
    return r


def rbf_svm(fi, X_tr, X_te, trl, tel):
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.model_selection import GridSearchCV
    sc = StandardScaler().fit(X_tr); A, B = sc.transform(X_tr), sc.transform(X_te)
    d = A.shape[1]
    g = GridSearchCV(SVC(kernel='rbf'), {'C': p92.C_GRID, 'gamma': [0.1 / d, 1.0 / d, 10.0 / d]},
                     cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=fi), n_jobs=1).fit(A, trl)
    return g.score(B, tel), g.score(A, trl)


def main():
    _, labels = load_orbit5k(); labels = np.array(labels)
    dgms_all = {c: pickle.load(open(p92.CACHE_DIR / c, 'rb')) for c in CACHES}
    idx = np.arange(len(labels))
    if N_SUB:
        rs = np.random.default_rng(0)
        idx = np.sort(np.concatenate([rs.choice(np.where(labels == c)[0], N_SUB, replace=False)
                                      for c in np.unique(labels)]))
        labels = labels[idx]; dgms_all = {c: [d[i] for i in idx] for c, d in dgms_all.items()}
    folds = list(StratifiedKFold(n_splits=p92.N_FOLDS, shuffle=True, random_state=SEED).split(labels, labels))
    t0 = time.time()
    res = Parallel(n_jobs=p92.N_JOBS)(delayed(one_fold)(fi, tri, tei, dgms_all, labels)
                                      for fi, (tri, tei) in enumerate(folds))
    rows = [{'method': METHOD, 'seed': SEED, 'fold': fi, 'n': len(labels), **r} for fi, r in enumerate(res)]
    tag = f'{METHOD}_seed{SEED}' + (f'_sub{N_SUB}' if N_SUB else '')
    with open(OUT / f'{tag}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    m = lambda k: 100 * np.mean([r[k] for r in res])
    print(f'{tag}: LK {m("wlk_fix_te"):.2f}  LK-q {m("wlk_qt_te"):.2f}  XGB {m("xgb_te"):.2f}  RBF {m("rbf_te"):.2f}  '
          f'dim {res[0]["dim"]}  ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
