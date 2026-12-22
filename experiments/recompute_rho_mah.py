"""Replace rho_mahalanobis in stored analyze_gamma_filt files by the Ledoit-Wolf margin of the paper
(analyze_gamma_filt.kernel_mahalanobis), leaving every other column as it is.

Until 2026-12-21 the column held kernel_mahalanobis_ridge.  Each row's embedding and gram are rebuilt
exactly as analyze_gamma_filt.process_one builds them, and the stored gamma_hat must be reproduced to
1e-6: a row that does not match comes from other diagrams, and the task fails.

    python experiments/recompute_rho_mah.py run --csv <file> --dataset MUTAG [--seed 0] [--K 200] [--sigma 1e-3]
    python experiments/recompute_rho_mah.py apply      # after every run task: write the columns back

`run` writes results/filtration_grid/analysis/mah_lw/<file stem>[_seed<S>].csv.  `apply` first checks that
every row of a file is covered, keeps the old values as rho_mahalanobis_ridge and adds lw_shrinkage.
"""
import sys; sys.path.insert(0, '.')
import argparse
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from embedding.nonuniform import WeightedLandmarkKernel, init_nonuniform_from_data
from experiments.analyze_gamma_filt import (OUT_DIR, _N_CLASSES, _POOL_MODULE, _auto_L, empirical_gamma,
                                            kernel_mahalanobis, kernel_mahalanobis_ridge)
from experiments.grid_common import build_graph_diagrams
from utils.datasets import load_dataset
from utils.persistence import GRAPH_DIAGRAM_TAG

LW_DIR = OUT_DIR / 'mah_lw'
KEY = ['seed', 'fold', 'filt']
W = {}


def _init(w):
    W.update(w)


def one(job):
    seed, fold, filt = job
    y, n_classes = W['labels'], W['n_classes']
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42 + seed)
    tr = list(skf.split(np.zeros_like(y), y))[fold][0]
    D = [W['dgms'][filt][i] for i in tr]; yt = y[tr]
    emb = init_nonuniform_from_data([[D[i] for i in np.where(yt == c)[0]] for c in range(n_classes)],
                                    K=W['K'], L=W['L'], n_diagram=1, seed=42 + seed)
    X = emb.embed_dataset(D)
    G = WeightedLandmarkKernel(omega=np.ones(X.shape[1]), sigma=W['sigma']).gram_matrix(X)
    rho, a = kernel_mahalanobis(G, yt, n_classes)
    return dict(seed=seed, fold=fold, filt=filt, gamma_check=empirical_gamma(G, yt, n_classes),
                ridge_check=kernel_mahalanobis_ridge(G, yt, n_classes), rho_mahalanobis=rho, lw_shrinkage=a)


def run(a):
    src = Path(a.csv); df = pd.read_csv(src)
    if 'lw_shrinkage' in df.columns:
        sys.exit(f'{src.name} already holds the Ledoit-Wolf margin')
    if a.seed is not None:
        df = df[df.seed == a.seed]
    rows = df.dropna(subset=['wlk_acc'])            # rows without diagrams or folds have no statistics
    graphs, labels = load_dataset(a.dataset)
    names = set(rows.filt)
    dgms = build_graph_diagrams(dataset_name=a.dataset, graphs=graphs, extended=True, union_h0=True,
                                pool=[c for c in _POOL_MODULE[a.dataset].POOL if c['name'] in names])
    W.update(labels=np.array(labels), n_classes=_N_CLASSES[a.dataset], dgms=dgms, K=a.K, sigma=a.sigma,
             L=_auto_L([d for ds in dgms.values() for d in ds]))
    jobs = [(int(s), int(f), t) for s, f, t in rows[KEY].itertuples(index=False)]
    # an executor, not mp.Pool: if a worker dies it raises instead of waiting forever
    ctx = mp.get_context('fork' if sys.platform.startswith('linux') else 'spawn')
    with ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=_init, initargs=(dict(W),)) as pool:
        new = pd.DataFrame(list(pool.map(one, jobs)))
    m = new.merge(rows[KEY + ['gamma_hat', 'rho_mahalanobis']], on=KEY, suffixes=('', '_stored'))
    assert len(m) == len(rows), 'duplicate rows in the source file'
    bad = ~np.isclose(m.gamma_check, m.gamma_hat, rtol=1e-6, atol=1e-9)
    print(f'{src.name} seed={a.seed} K={a.K} sigma={a.sigma:g} tag={GRAPH_DIAGRAM_TAG}: {len(m)} rows, '
          f'gamma_hat mismatches {int(bad.sum())}, '
          f'ridge median rel. diff {(m.ridge_check / m.rho_mahalanobis_stored - 1).abs().median():.1e}, '
          f'LW shrinkage {m.lw_shrinkage.min():.3f}-{m.lw_shrinkage.max():.3f}, NaN {int(m.rho_mahalanobis.isna().sum())}')
    if bad.any() and not a.allow_mismatch:
        print(m[bad][KEY + ['gamma_check', 'gamma_hat']].head(10).to_string(index=False))
        sys.exit('stored rows not reproduced; nothing written')
    LW_DIR.mkdir(parents=True, exist_ok=True)
    out = LW_DIR / (src.stem + (f'_seed{a.seed}' if a.seed is not None else '') + '.csv')
    m.assign(source=str(src.resolve().relative_to(OUT_DIR)))[KEY + ['rho_mahalanobis', 'lw_shrinkage', 'source']].to_csv(out, index=False)
    print('wrote', out)


def apply(a):
    new = pd.concat([pd.read_csv(f) for f in sorted(LW_DIR.glob('*.csv'))], ignore_index=True)
    done = {}
    for source, g in new.groupby('source'):
        df = pd.read_csv(OUT_DIR / source)
        if 'lw_shrinkage' in df.columns:
            print(f'{source}: already applied'); continue
        assert not g.duplicated(KEY).any(), source
        m = df[KEY + ['wlk_acc']].merge(g, on=KEY, how='left')
        missing = m.wlk_acc.notna() & m.source.isna()
        if missing.any():
            sys.exit(f'{source}: {int(missing.sum())} rows not recomputed (seeds {sorted(m[missing].seed.unique())}); nothing written')
        i = df.columns.get_loc('rho_mahalanobis')
        df = df.rename(columns={'rho_mahalanobis': 'rho_mahalanobis_ridge'})
        df.insert(i, 'lw_shrinkage', m.lw_shrinkage.values); df.insert(i, 'rho_mahalanobis', m.rho_mahalanobis.values)
        done[source] = df
    for source, df in done.items():                 # only once every file has passed
        tmp = OUT_DIR / (source + '.tmp'); df.to_csv(tmp, index=False); os.replace(tmp, OUT_DIR / source)
        print(f'{source}: {len(df)} rows updated')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest='cmd', required=True)
    r = s.add_parser('run')
    r.add_argument('--csv', required=True); r.add_argument('--dataset', required=True, choices=list(_N_CLASSES))
    r.add_argument('--seed', type=int); r.add_argument('--K', type=int, default=200)
    r.add_argument('--sigma', type=float, default=1e-3); r.add_argument('--workers', type=int, default=8)
    r.add_argument('--allow-mismatch', action='store_true', help='testing only')
    s.add_parser('apply')
    a = p.parse_args()
    run(a) if a.cmd == 'run' else apply(a)
