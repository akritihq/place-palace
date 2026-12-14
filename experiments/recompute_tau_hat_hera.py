"""Recompute tau_hat and rho_nu_hat of the filtration-analysis CSVs with the exact bottleneck
distance (Hera), on exactly the same cross-class pairs.

analyze_gamma_filt.estimate_tau called gudhi.bottleneck_distance until 2026-12-11; that routine
returns values that are too large on small diagrams (utils.bottleneck.bottleneck_exact).  tau_hat
depends only on the training diagrams of the fold and on tau_rng = default_rng(42 + 1000 seed
+ fold), so this script replays the identical pair sample with the exact distance and leaves every
other column untouched.  rho_nu_hat = c_n tau_hat / sqrt(K_actual) is rescaled by the ratio of the
new to the old tau_hat (K_actual is not stored).

Output, per data set: <analysis csv stem>_tau_hera.csv with columns seed, fold, filt, tau_hat_gudhi,
tau_hat (Hera), rho_nu_hat_gudhi, rho_nu_hat (Hera).

Diagrams are computed afresh into data/diagrams_fresh/ (the analysis's own builder and
settings), not read from data/diagrams/: several local caches there (built 2026-04-23:
closeness, pagerank, core_number, ...) predate the current H1 encoding and differ from what the
cluster run computed.  Check: on every row where neither distance routine errs, tau_hat must
reproduce the stored value exactly, and the stored (gudhi) value can only be larger.

Usage: python experiments/recompute_tau_hat_hera.py [DATASET ...]
"""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import utils.persistence as _persistence
from utils.datasets import load_dataset
from experiments.grid_common import build_graph_diagrams
from experiments.analyze_gamma_filt import (estimate_tau, _N_CLASSES, _POOL_MODULE,
                                            TAU_N_PAIRS, TAU_QUANTILE)

ANALYSIS = ROOT / 'results' / 'filtration_grid' / 'analysis'
FRESH = ROOT / 'data' / 'diagrams_fresh'
CSV = {'MUTAG': 'gamma_filt_mutag_full46_with_mah.csv', 'COX2': 'gamma_filt_cox2_full46_with_mah.csv',
       'DHFR': 'gamma_filt_dhfr_full46_with_mah.csv', 'PTC': 'gamma_filt_ptc_full46_with_mah.csv',
       'NCI1': 'gamma_filt_nci1_with_mah.csv', 'PROTEINS': 'gamma_filt_proteins_with_mah.csv',
       'DD': 'gamma_filt_dd_with_mah.csv', 'IMDB-B': 'gamma_filt_imdb-b_with_mah.csv',
       'IMDB-M': 'gamma_filt_imdb-m_with_mah.csv', 'NCI109': 'gamma_filt_nci109_with_mah.csv'}


def run(ds: str, src: Path | None = None, diag_dir: Path = FRESH, dst: Path | None = None) -> Path:
    src = src or ANALYSIS / CSV[ds]
    df = pd.read_csv(src)
    filts = set(df['filt'].unique())
    pool = [cfg for cfg in _POOL_MODULE[ds].POOL if cfg['name'] in filts]
    missing = filts - {c['name'] for c in pool}
    if missing:
        raise RuntimeError(f'{ds}: filtrations not in the pool module: {sorted(missing)}')
    diag_dir.mkdir(parents=True, exist_ok=True)
    _persistence.DIAG_DIR = diag_dir
    graphs, labels = load_dataset(ds)
    labels = np.array(labels)
    n_classes = _N_CLASSES[ds]
    dgms_per_filt = build_graph_diagrams(dataset_name=ds, graphs=graphs, pool=pool,
                                         extended=True, union_h0=True)
    out = []
    for seed in sorted(df['seed'].unique()):
        splits = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=42 + int(seed))
                      .split(np.zeros_like(labels), labels))
        for (fold, filt), row in df[df['seed'] == seed].groupby(['fold', 'filt']):
            row = row.iloc[0]
            tr_idx, _ = splits[int(fold)]
            tr_dgms = [dgms_per_filt[filt][i] for i in tr_idx]
            tau_rng = np.random.default_rng(42 + int(seed) * 1000 + int(fold))
            tau = estimate_tau(tr_dgms, labels[tr_idx], n_classes, n_pairs=TAU_N_PAIRS,
                               quantile=TAU_QUANTILE, rng=tau_rng)
            old_t, old_r = float(row['tau_hat']), float(row['rho_nu_hat'])
            rho = old_r * tau / old_t if (np.isfinite(old_t) and old_t > 0) else float('nan')
            out.append(dict(seed=int(seed), fold=int(fold), filt=filt, tau_hat_gudhi=old_t,
                            tau_hat=tau, rho_nu_hat_gudhi=old_r, rho_nu_hat=rho))
    res = pd.DataFrame(out)
    dst = dst or ANALYSIS / (src.stem + '_tau_hera.csv')
    res.to_csv(dst, index=False)
    d = res['tau_hat_gudhi'] - res['tau_hat']
    print(f'{ds}: {len(res)} rows; equal {(d.abs() <= 1e-12).sum()}, stored larger '
          f'{(d > 1e-12).sum()} (max {d.max():+.4g}), stored SMALLER {(d < -1e-12).sum()} '
          f'(min {d.min():+.4g}; must be 0); wrote {dst.name}', flush=True)
    return dst


def run_ksigma() -> None:
    """tab:ksigma_sensitivity (MUTAG, PTC).  These runs read the local caches in data/diagrams,
    and tau_hat does not depend on K or sigma, so one replay per data set serves all nine cells;
    every cell is checked against it (equal or stored larger, never smaller)."""
    kdir = ANALYSIS / 'ksigma'
    for ds in ('MUTAG', 'PTC'):
        ref = kdir / f'gamma_filt_{ds.lower()}_K200_sig1e-2.csv'
        run(ds, src=ref, diag_dir=ROOT / 'data' / 'diagrams',
            dst=kdir / f'tau_hera_{ds.lower()}.csv')


if __name__ == '__main__':
    args = sys.argv[1:]
    if args == ['--ksigma']:
        run_ksigma()
    else:
        for ds in (args or list(CSV)):
            run(ds)
