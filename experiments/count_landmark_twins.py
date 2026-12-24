"""Duplicate landmarks in the graph-table configurations (K = 200, alpha = 0.75, seed 42 + s, the
training part of each fold), with class-aware FPS as it is and with fps_dedupe=True.

A twin is a landmark whose position another landmark also holds.  Its d_NN is 0, so its radius is the
lower clip tau/2 (then capped) whatever alpha is.  'lowered' counts twins whose radius would be larger
with d_NN taken to the nearest distinct landmark.

    python experiments/count_landmark_twins.py --dataset MUTAG [--seeds 0 1 2 3 4] [--workers 8]
Writes results/filtration_grid/analysis/dedupe/twins_<dataset>.csv, one row per (seed, fold, filt).
"""
import sys; sys.path.insert(0, '.')
import argparse
import multiprocessing as mp
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from embedding.nonuniform import clip_and_cap, init_nonuniform_from_data
from experiments.analyze_gamma_filt import OUT_DIR, _N_CLASSES, _POOL_MODULE, _auto_L
from experiments.exp_outer_test_selected_filt import _ANALYSIS_CSV
from experiments.grid_common import build_graph_diagrams
from utils.datasets import load_dataset

W = {}


def twins(P):
    D = np.abs(P[:, None] - P[None]).max(2); np.fill_diagonal(D, np.inf)
    return D, D.min(1) == 0


def one(job):
    seed, fold, filt = job
    y, nc = W['y'], W['nc']
    tr = list(StratifiedKFold(10, shuffle=True, random_state=42 + seed).split(np.zeros_like(y), y))[fold][0]
    dg = [W['dgms'][filt][i] for i in tr]; yt = y[tr]
    byc = [[dg[i] for i in np.where(yt == c)[0]] for c in range(nc)]
    row = dict(seed=seed, fold=fold, filt=filt)
    for tag, dd in (('asis', False), ('dedupe', True)):
        try:
            e = init_nonuniform_from_data(byc, K=200, L=W['L'], n_diagram=1, seed=42 + seed, fps_dedupe=dd)
        except ValueError:
            row[f'{tag}_K'] = 0; continue
        P, r = e.positions, e.radii
        D, tw = twins(P)
        free = clip_and_cap(0.75 * np.where(D == 0, np.inf, D).min(1), P, e.tau)   # d_NN to the nearest distinct landmark
        cut = tw & (free > r + 1e-12)
        row.update({f'{tag}_K': len(P), f'{tag}_distinct': len(np.unique(P, axis=0)), f'{tag}_twins': int(tw.sum()),
                    f'{tag}_lowered': int(cut.sum()),
                    f'{tag}_lowered_ratio_min': float((r[cut] / free[cut]).min()) if cut.any() else np.nan})
    return row


def _init(w):
    W.update(w)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--dataset', required=True, choices=list(_N_CLASSES))
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4]); p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    filts = sorted(pd.read_csv(OUT_DIR / _ANALYSIS_CSV[a.dataset]).filt.unique())
    g, y = load_dataset(a.dataset)
    dgms = build_graph_diagrams(dataset_name=a.dataset, graphs=g, extended=True, union_h0=True,
                                pool=[c for c in _POOL_MODULE[a.dataset].POOL if c['name'] in set(filts)])
    w = dict(y=np.array(y), nc=_N_CLASSES[a.dataset], dgms=dgms, L=_auto_L([d for x in dgms.values() for d in x]))
    jobs = [(s, f, t) for s in a.seeds for f in range(10) for t in filts if t in dgms]
    ctx = mp.get_context('fork' if sys.platform.startswith('linux') else 'spawn')
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=_init, initargs=(w,)) as ex:
        df = pd.DataFrame(list(ex.map(one, jobs, chunksize=4)))
    out = OUT_DIR / 'dedupe'; out.mkdir(parents=True, exist_ok=True); df.to_csv(out / f'twins_{a.dataset.lower()}.csv', index=False)
    g = df.groupby('filt')[['asis_twins', 'asis_lowered', 'dedupe_twins', 'dedupe_K']].mean()
    print(f"{a.dataset}: {len(df)} configurations; with twins {(df.asis_twins > 0).mean():.0%}, mean twins "
          f"{df.asis_twins.mean():.1f}, lowered {df.asis_lowered.mean():.1f} of 200; after dedupe twins "
          f"{df.dedupe_twins.max()} max, K {df.dedupe_K.min()}-{df.dedupe_K.max()}")
    print(g.sort_values('asis_lowered', ascending=False).head(8).round(1).to_string())


if __name__ == '__main__':
    main()
