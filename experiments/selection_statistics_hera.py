"""tau_hat / rho_nu_hat rows of tab:selection_statistics, tab:complementarity and
tab:ksigma_sensitivity, recomputed with the exact bottleneck distance (Hera) on the same
cross-class pairs (recompute_tau_hat_hera.py), next to the stored gudhi values.

Aggregation as results/paper_II/agg_paper2.py: mean of each statistic and of wlk_acc per
filtration over (seed, fold), then Spearman across filtrations.

Inputs
  ksigma: results/filtration_grid/analysis/ksigma/gamma_filt_<ds>_K<K>_sig<s>.csv, the
          K=200, sigma=1e-3 cell being results/filtration_grid/analysis/gamma_filt_<ds>.csv
          (as results/paper_II/raw/ksigma links it); replay ksigma/tau_hera_<ds>.csv.
  headline: the pre-cap analysis CSVs behind tab:selection_statistics (git cd871cc^, files
          results/filtration_grid/analysis/gamma_filt_<ds>_full46_with_mah.csv and
          gamma_filt_nci1.csv), extracted to --precap-dir, with replays <stem>_tau_hera.csv.

Usage: python experiments/selection_statistics_hera.py [--precap-dir DIR]
Writes results/paper_II/tables/tab_ksigma_tau_hera.csv and, with --precap-dir,
       results/paper_II/tables/tab_selection_statistics_tau_hera.csv
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / 'results' / 'filtration_grid' / 'analysis'
OUT = ROOT / 'results' / 'paper_II' / 'tables'
KEY = ['seed', 'fold', 'filt']


def spear(df, col, acc='wlk_acc'):
    g = df.groupby('filt')[[col, acc]].mean().dropna()
    if len(g) < 3 or g[col].nunique() < 2:
        return float('nan')
    return float(spearmanr(g[col], g[acc])[0])


def corrected(df: pd.DataFrame, replay: pd.DataFrame) -> pd.DataFrame:
    """Attach Hera tau_hat to df (same seed, fold, filt); rho_nu rescaled by the tau ratio."""
    m = df.merge(replay[KEY + ['tau_hat']].rename(columns={'tau_hat': 'tau_hera'}), on=KEY, how='left')
    d = m['tau_hat'] - m['tau_hera']
    # a stored value below the exact one means that row's diagrams or pairs differ from the
    # replay (NCI1: one fold, seed 1 fold 8, 4 of 698 rows); tolerate up to 1% of rows
    bad = int((d < -1e-12).sum())
    if bad > 0.01 * len(m):
        raise RuntimeError(f'{bad} rows with stored tau_hat below the exact value: replay does not match')
    m['rho_nu_hera'] = m['rho_nu_hat'] * m['tau_hera'] / m['tau_hat']
    m.attrs['rows_inflated'] = int((d > 1e-12).sum())
    m.attrs['rows_not_replayed'] = bad
    return m


def row(m, **kw):
    return dict(**kw, rows=len(m), rows_inflated=m.attrs['rows_inflated'],
                rows_not_replayed=m.attrs['rows_not_replayed'],
                tau_gudhi=spear(m, 'tau_hat'), tau_hera=spear(m, 'tau_hera'),
                rho_nu_gudhi=spear(m, 'rho_nu_hat'), rho_nu_hera=spear(m, 'rho_nu_hera'))


def ksigma():
    out = []
    for ds in ('mutag', 'ptc'):
        replay = pd.read_csv(ANALYSIS / 'ksigma' / f'tau_hera_{ds}.csv')
        for K in (100, 200, 500):
            for s in ('1e-4', '1e-3', '1e-2'):
                f = ANALYSIS / 'ksigma' / f'gamma_filt_{ds}_K{K}_sig{s}.csv'
                if not f.exists():
                    f = ANALYSIS / f'gamma_filt_{ds}.csv'
                out.append(row(corrected(pd.read_csv(f), replay), dataset=ds.upper(), K=K, sigma=s))
    t = pd.DataFrame(out)
    t.to_csv(OUT / 'tab_ksigma_tau_hera.csv', index=False)
    return t


def headline(precap: Path):
    out = []
    for ds, stem in [('COX2', 'gamma_filt_cox2_full46_with_mah'), ('DHFR', 'gamma_filt_dhfr_full46_with_mah'),
                     ('MUTAG', 'gamma_filt_mutag_full46_with_mah'), ('NCI1', 'gamma_filt_nci1'),
                     ('PTC', 'gamma_filt_ptc_full46_with_mah')]:
        m = corrected(pd.read_csv(precap / f'{stem}.csv'), pd.read_csv(precap / f'{stem}_tau_hera.csv'))
        out.append(row(m, dataset=ds, n_filt=int(m.dropna(subset=['wlk_acc'])['filt'].nunique())))
    t = pd.DataFrame(out)
    t.to_csv(OUT / 'tab_selection_statistics_tau_hera.csv', index=False)
    return t


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--precap-dir', type=Path)
    a = ap.parse_args()
    with pd.option_context('display.width', 200, 'display.float_format', '{:+.3f}'.format):
        print(ksigma().to_string(index=False))
        if a.precap_dir:
            print(headline(a.precap_dir).to_string(index=False))
