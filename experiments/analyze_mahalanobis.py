"""
Compute Mahalanobis distance between class means (Ledoit-Wolf shrunk
covariance) for each filtration in the filtration-grid pool, across
seeds × folds, and compare rank correlation to linear accuracy.

Scope: this is the v1 selection study, on the explicit uniform-grid embedding (grid_common.embed_fold).
It is shipped as a reference for the Ledoit-Wolf Mahalanobis distance with data-driven shrinkage
(compute_mahalanobis; its shrinkage and distance equal those of sklearn.covariance.LedoitWolf).
The rho_Mah columns of the current PALACE tables do NOT come from this script: they come from
analyze_gamma_filt.kernel_mahalanobis, the same Ledoit-Wolf margin computed from the landmark-kernel
gram matrix on the span of the training images (until rc4's first version it was a fixed ridge,
kernel_mahalanobis_ridge).

Known issue: when the estimated shrinkage is exactly 0, mahalanobis_woodbury falls back to a
formula that is not the pseudo-inverse quadratic form; do not port that branch.

Implementation uses Woodbury identity on the (n × n) Gram matrix so
the per-filtration cost is O(n² d) rather than O(d³), tractable even
at ℓ ~ 30,000.

Usage (single dataset, single seed):
    python experiments/analyze_mahalanobis.py --dataset MUTAG

Full chemical sweep (5 seeds × 10 folds × 4 datasets, ~recommended
cluster run):
    for ds in MUTAG COX2 DHFR PTC; do
        for s in 0 1 2 3 4; do
            python experiments/analyze_mahalanobis.py \
                --dataset $ds --seeds $s
        done
    done

Output is written incrementally (one CSV row per (seed, fold, filt))
so partial runs can be resumed: re-running with the same arguments
skips (seed, fold, filt) triples already present in the output CSV.

Output path:
    results/filtration_grid/analysis/mahalanobis_{dataset}.csv
"""
from __future__ import annotations
import sys; sys.path.insert(0, '.')

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from scipy.stats import spearmanr, kendalltau

from utils.datasets import load_dataset
from experiments.grid_common import build_graph_diagrams, embed_fold
from experiments import pool_chemical, pool_social


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = ROOT / 'results' / 'filtration_grid' / 'analysis'
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)


def _ledoit_wolf_shrinkage(Y: np.ndarray, trace_est: float) -> float:
    """Replicate sklearn's LedoitWolf shrinkage α ∈ [0,1] toward
    τ·I where τ = tr(Σ̂)/d.  Formula from Ledoit & Wolf (2004)
    Theorem 3.2, using only (n × n) Gram computations.

    S = Y^T Y / n  (not formed).  Let d = features, n = samples,
    F = τ I.  Then α = min(1, β² / δ²) where
      δ² = ||S - F||_F² / d  (computed via Gram)
      β² = (1/(n² d)) Σ_i ||y_i y_i^T - S||_F²  (Ledoit-Wolf form;
           computed via the Gram matrix G = Y Y^T / n).
    """
    n, d = Y.shape
    if n < 2:
        return 0.0
    # Gram-based reformulations.  S = Y^T Y / n.
    # ||S||_F² = tr(S^T S) = tr( (Y^T Y / n)^T (Y^T Y / n) ) = tr(G G) * (1/n²)·n²
    #   actually: S = Y^T Y / n; S^T S = (Y^T Y Y^T Y)/n²
    #   tr(S^T S) = tr((Y^T Y / n)²) = tr(Y^T Y Y^T Y)/n²
    #   = tr((Y Y^T)²) / n² = tr(G²) where G = YY^T / n
    G = (Y @ Y.T) / n
    fro_S2 = float(np.sum(G * G))           # tr(S²) = tr(G²) via cyclic property
    tr_S = float(np.trace(G))               # tr(S) = tr(G)
    d_eff = d
    delta2 = (fro_S2 - (tr_S ** 2) / d_eff) / d_eff
    # β² : Ledoit-Wolf's "b²" estimator, n-dependent
    # b̄² = (1/n²) Σ_i ||y_i y_i^T / 1 - S||_F²  (using definitional form).
    # Efficient form: ||y_i y_i^T||_F² = (y_i^T y_i)² = G_ii² · n²  (since y_i^T y_i = n * G_ii)
    # <y_i y_i^T, S>  = y_i^T S y_i = (1/n) y_i^T Y^T Y y_i = (1/n) ||Y y_i||²
    #                 = (1/n) * [row_i of (Y Y^T) @ Y]... actually:
    # (Y y_i)_j = sum_k Y_jk y_ik  =  (Y Y^T)_{j,i} * ... no, Y y_i means the vector whose j-th
    #   entry is sum_k Y_jk y_ik. That is (Y Y^T)[:,i] times 1? no.
    # Cleaner: Y y_i = Y @ Y[i,:] = Y Y^T e_i?? No, Y @ Y[i,:] is a (n,)-vector whose j-th
    #   entry is sum_k Y_jk Y_ik = (Y Y^T)_{j,i}.  So Y y_i = (Y Y^T) e_i = n G e_i.
    #   Thus y_i^T Y^T Y y_i = (Y y_i)^T (Y y_i) = n² ||G e_i||² = n² Σ_j G_ji².
    # So y_i^T S y_i = (1/n) * n² Σ_j G_ji² = n Σ_j G_ji².
    # ||y_i y_i^T - S||_F² = ||y_i y_i^T||_F² - 2<y_i y_i^T, S> + ||S||_F²
    #                     = (y_i^T y_i)² - 2 y_i^T S y_i + ||S||_F²
    #                     = (n G_ii)² - 2n Σ_j G_ji² + fro_S2
    y_norm_sq = np.diag(G) * n      # y_i^T y_i = n * G_ii
    row_sq    = np.sum(G * G, axis=1) * (n**2)   # n² Σ_j G_ji²
    yy_fro_sq = y_norm_sq ** 2
    # y_i^T S y_i = (1/n) y_i^T Y^T Y y_i = (1/n) * n² Σ_j G_ji² = row_sq / n
    yiSyi     = row_sq / n
    per_i     = yy_fro_sq - 2 * yiSyi + fro_S2
    b2        = np.sum(per_i) / (n ** 2) / d_eff
    b2        = min(b2, delta2)     # Ledoit-Wolf clipping
    alpha     = b2 / delta2 if delta2 > 0 else 0.0
    return float(max(0.0, min(1.0, alpha)))


def mahalanobis_woodbury(mu_diff: np.ndarray, Y: np.ndarray,
                         shrinkage: float, tau: float) -> float:
    """Compute (μ_+ − μ_−)^T Σ_shrunk^{-1} (μ_+ − μ_−) using Woodbury
    on the (n × n) Gram matrix, avoiding the (d × d) inverse.

    Σ_shrunk = (1 − α) Y^T Y / n + α τ I, with α = shrinkage, τ = tr(Σ̂)/d.
    Woodbury gives
        Σ_shrunk^{-1} v = (1 / (α τ)) [ v − β Y^T (I + β G)^{-1} (Y v / n) ]
    where β = (1 − α)/(α τ).
    """
    n, d = Y.shape
    alpha = shrinkage
    if alpha <= 0 or tau <= 0:
        # Fallback: plain Σ^{-1} likely singular.  Use pseudo-inverse via Gram.
        # Project mu_diff onto row-span of Y and solve there.
        G = (Y @ Y.T) / n
        Ymu = Y @ mu_diff / n   # (n,)
        try:
            w = np.linalg.solve(G + 1e-10 * np.eye(n), Ymu)
            return float(w @ (Y @ mu_diff) / n)
        except np.linalg.LinAlgError:
            return float('nan')
    beta = (1 - alpha) / (alpha * tau)
    Ymu = Y @ mu_diff / n       # (n,)
    # Solve (I + β G) x = β Ymu
    G = (Y @ Y.T) / n
    rhs = beta * Ymu
    x = np.linalg.solve(np.eye(n) + beta * G, rhs)
    # Σ_shrunk^{-1} v = (1/(ατ)) [v − Y^T x]
    inv_v = (mu_diff - Y.T @ x) / (alpha * tau)
    q = float(mu_diff @ inv_v)
    return max(q, 0.0)


def compute_mahalanobis(X_tr: np.ndarray, y_tr: np.ndarray,
                        n_classes: int) -> tuple[float, float, float]:
    """Returns (min pairwise Mahalanobis, LW shrinkage α, trace(pooled Σ̂))."""
    # Pool within-class centered data
    pooled_centered = []
    means = np.zeros((n_classes, X_tr.shape[1]))
    counts = np.zeros(n_classes, dtype=int)
    for c in range(n_classes):
        mask = (y_tr == c)
        Xc = X_tr[mask]
        counts[c] = int(mask.sum())
        if counts[c] == 0:
            continue
        means[c] = Xc.mean(axis=0)
        if counts[c] >= 2:
            pooled_centered.append(Xc - means[c])
    if not pooled_centered:
        return float('nan'), float('nan'), float('nan')
    Y = np.vstack(pooled_centered).astype(np.float64)
    n, d = Y.shape
    # tr(Σ̂) = ||Y||_F² / n
    tr_sigma = float(np.sum(Y * Y) / n)
    tau = tr_sigma / d
    alpha = _ledoit_wolf_shrinkage(Y, tr_sigma)
    # Pairwise min Mahalanobis via Woodbury
    best = float('inf')
    for a in range(n_classes):
        if counts[a] == 0:
            continue
        for b in range(a + 1, n_classes):
            if counts[b] == 0:
                continue
            q = mahalanobis_woodbury(means[a] - means[b], Y, alpha, tau)
            m = float(np.sqrt(q))
            if m < best:
                best = m
    return (best if np.isfinite(best) else float('nan'),
            float(alpha), float(tr_sigma))


CSV_FIELDS = [
    'dataset', 'seed', 'fold', 'filt', 'n_scales', 'tau_method',
    'ell', 'R_max_tr', 'mahalanobis', 'lw_shrinkage', 'trace_pooled',
    't_embed_s', 't_mah_s',
]


def _load_existing(out_path: Path) -> set:
    """Return the set of (seed, fold, filt) triples already in the output CSV."""
    if not out_path.exists():
        return set()
    try:
        df = pd.read_csv(out_path)
    except Exception:
        return set()
    if len(df) == 0 or not {'seed', 'fold', 'filt'} <= set(df.columns):
        return set()
    return {(int(r.seed), int(r.fold), str(r.filt)) for r in df.itertuples()}


def _append_row(out_path: Path, row: dict) -> None:
    """Append a single row to the CSV, creating the header if needed."""
    write_header = not out_path.exists()
    with open(out_path, 'a') as f:
        if write_header:
            f.write(','.join(CSV_FIELDS) + '\n')
        f.write(','.join(str(row.get(k, '')) for k in CSV_FIELDS) + '\n')


def run(dataset: str, pool_module, n_classes: int,
        out_path: Path,
        seeds: list[int],
        n_scales: int = 10, tau_method: str = 'proxy',
        folds: list | None = None,
        restrict_to_cluster_pool: bool = True) -> None:
    """Stream rows to out_path, skipping (seed, fold, filt) triples already present."""
    if folds is None:
        folds = list(range(10))
    print(f'[{dataset}] loading graphs…', flush=True)
    graphs, labels = load_dataset(dataset)
    labels = np.array(labels)

    pool = pool_module.POOL
    if restrict_to_cluster_pool:
        cluster_csv = ROOT / 'results' / 'filtration_grid' / f'{dataset.lower()}_records.csv'
        if cluster_csv.exists():
            existing = pd.read_csv(cluster_csv)
            cluster_filts = set(existing['filt'].unique())
            pool = [cfg for cfg in pool if cfg['name'] in cluster_filts]
            print(f'[{dataset}] restricted to cluster pool: {len(pool)} filtrations', flush=True)

    print(f'[{dataset}] computing diagrams for {len(pool)} filtrations (cached where possible)…', flush=True)
    t0 = time.time()
    diagrams_per_filt = build_graph_diagrams(
        dataset_name=dataset,
        graphs=graphs,
        pool=pool,
        extended=True,
        union_h0=True,
    )
    print(f'  diagrams done in {time.time()-t0:.1f}s', flush=True)

    done = _load_existing(out_path)
    if done:
        print(f'[{dataset}] resuming: {len(done)} (seed,fold,filt) triples already in {out_path.name}', flush=True)

    ELL_MAX = 30000
    DIAG_MAX_PTS = 2000

    for seed in seeds:
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42 + seed)
        splits = list(skf.split(np.zeros_like(labels), labels))
        for fold in folds:
            tr_idx, te_idx = splits[fold]
            print(f'\n---- seed {seed} fold {fold} ----', flush=True)
            for i, cfg in enumerate(pool):
                filt = cfg['name']
                if (seed, fold, filt) in done:
                    continue
                dgms = diagrams_per_filt[filt]
                max_pts = max((d.shape[0] for d in dgms if d.size), default=0)
                if max_pts > DIAG_MAX_PTS:
                    _append_row(out_path, {
                        'dataset': dataset, 'seed': seed, 'fold': fold, 'filt': filt,
                        'n_scales': n_scales, 'tau_method': tau_method,
                        'ell': -1, 'R_max_tr': 'nan',
                        'mahalanobis': 'nan', 'lw_shrinkage': 'nan',
                        'trace_pooled': 'nan', 't_embed_s': 0.0, 't_mah_s': 0.0,
                    })
                    continue
                t0 = time.time()
                X_tr, X_te, meta = embed_fold(
                    diagrams=dgms, labels=labels, tr_idx=tr_idx, te_idx=te_idx,
                    n_classes=n_classes, tau_method=tau_method, n_scales=n_scales,
                )
                t_embed = time.time() - t0
                if meta['ell'] > ELL_MAX:
                    mah, shrinkage, tr_sigma, t_mah = float('nan'), float('nan'), float('nan'), 0.0
                else:
                    t1 = time.time()
                    try:
                        mah, shrinkage, tr_sigma = compute_mahalanobis(
                            X_tr, labels[tr_idx], n_classes)
                    except Exception as e:
                        print(f'  [{filt}] mahalanobis failed: {e}', flush=True)
                        mah, shrinkage, tr_sigma = float('nan'), float('nan'), float('nan')
                    t_mah = time.time() - t1
                _append_row(out_path, {
                    'dataset': dataset, 'seed': seed, 'fold': fold, 'filt': filt,
                    'n_scales': n_scales, 'tau_method': tau_method,
                    'ell': meta['ell'], 'R_max_tr': meta['R_max_tr'],
                    'mahalanobis': mah, 'lw_shrinkage': shrinkage,
                    'trace_pooled': tr_sigma,
                    't_embed_s': t_embed, 't_mah_s': t_mah,
                })
                del X_tr, X_te
            print(f'  seed {seed} fold {fold} done', flush=True)


_N_CLASSES = {'MUTAG': 2, 'COX2': 2, 'DHFR': 2, 'PTC': 2,
              'NCI1': 2, 'NCI109': 2, 'PROTEINS': 2, 'DD': 2,
              'IMDB-B': 2, 'IMDB-M': 3, 'REDDIT-5K': 5}
_POOL_MODULE = {
    'MUTAG': pool_chemical, 'COX2': pool_chemical, 'DHFR': pool_chemical,
    'PTC': pool_chemical,   'NCI1': pool_chemical, 'NCI109': pool_chemical,
    'PROTEINS': pool_social, 'DD': pool_social,
    'IMDB-B': pool_social,   'IMDB-M': pool_social,
    'REDDIT-5K': pool_social,
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=list(_N_CLASSES))
    p.add_argument('--seeds', type=int, nargs='+', default=[0],
                   help='Seeds to sweep (default: 0). Each seed is an independent 10-fold CV partition.')
    p.add_argument('--folds', type=int, nargs='+', default=None,
                   help='Folds within each seed (default: 0..9).')
    p.add_argument('--n-scales', type=int, default=10)
    p.add_argument('--no-restrict', action='store_true',
                   help='Use full pool (not just filtrations in the existing cluster CSV).')
    p.add_argument('--out-dir', default=str(ANALYSIS_DIR),
                   help='Where to write the output CSV (default: results/filtration_grid/analysis/).')
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'mahalanobis_{args.dataset.lower()}.csv'

    pool_module = _POOL_MODULE[args.dataset]
    n_classes = _N_CLASSES[args.dataset]

    print(f'--- Mahalanobis sweep: {args.dataset}, seeds={args.seeds}, '
          f'folds={args.folds or list(range(10))}, N={args.n_scales} ---', flush=True)
    wall_t0 = time.time()
    run(args.dataset, pool_module, n_classes,
        out_path=out_path,
        seeds=args.seeds, n_scales=args.n_scales,
        folds=args.folds,
        restrict_to_cluster_pool=not args.no_restrict)
    print(f'\n[{args.dataset}] wrote/appended to {out_path}', flush=True)
    print(f'[{args.dataset}] total wall-clock: {time.time()-wall_t0:.1f}s', flush=True)

    # Summary: average across folds×seeds and cross-reference with cluster CSV
    try:
        df = pd.read_csv(out_path)
        cluster_csv = ROOT / 'results' / 'filtration_grid' / f'{args.dataset.lower()}_records.csv'
        if not cluster_csv.exists():
            return
        cluster = pd.read_csv(cluster_csv)
        cluster = cluster[(cluster['n_scales'] == args.n_scales) &
                          (cluster['tau_method'] == 'proxy')]

        mah_avg = df.groupby('filt').agg(mah=('mahalanobis', 'mean'),
                                          ell=('ell', 'mean')).reset_index()
        cluster_avg = cluster.groupby('filt').agg(
            lin=('linear_acc', 'mean'),
            eta=('eta_hat', 'mean'),
            delta=('delta_hat', 'mean'),
            R=('R_max_tr', 'mean'),
        ).reset_index()
        cluster_avg['ratio_R'] = cluster_avg['delta'] / cluster_avg['R'].replace(0, np.nan)
        merged = mah_avg.merge(cluster_avg, on='filt').dropna()
        if len(merged) < 4:
            return

        print(f'\n=== {args.dataset} summary (Mahalanobis over {df["seed"].nunique()} seeds × {df["fold"].nunique()} folds) ===')
        print(f'{"stat":<22}  ρ        τ')
        for name, col in [('η̂ = Δ̂/√ℓ', 'eta'),
                          ('Δ̂/R̂', 'ratio_R'),
                          ('Mahalanobis (LW)', 'mah')]:
            s, _ = spearmanr(merged[col], merged['lin'])
            t, _ = kendalltau(merged[col], merged['lin'])
            print(f'{name:<22}  {s:+.3f}   {t:+.3f}')

        best = merged.sort_values('lin', ascending=False).iloc[0]
        for label, col in [('η̂', 'eta'), ('Δ̂/R̂', 'ratio_R'),
                           ('Mahalanobis', 'mah')]:
            order = merged.sort_values(col, ascending=False).reset_index(drop=True)
            rank = order[order['filt'] == best['filt']].index[0] + 1
            print(f"  best ({best['filt']} @ {best['lin']*100:.1f}%) rank by {label}: "
                  f"#{rank}/{len(merged)}")
    except Exception as e:
        print(f'[{args.dataset}] summary skipped: {e}', flush=True)


if __name__ == '__main__':
    main()
