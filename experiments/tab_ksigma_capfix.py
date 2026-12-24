"""tab:ksigma_sensitivity from the post-cap (K, sigma) grid on MUTAG and PTC.

Inputs: results/filtration_grid/analysis/ksigma_dedupe/ (cluster/wave_graph.sbatch tasks 740-829),
gamma_filt_<ds>_K<K>_sig<s>_seed<S>.csv
(cluster/wave_jmlr.sbatch tasks 82-171: analyze_gamma_filt.py, clearance cap enforced,
tau_hat by the exact bottleneck distance (Hera)).

Aggregation as results/paper_II/agg_paper2.py: mean of each statistic and of wlk_acc per
filtration over (seed, fold), then Spearman across filtrations.  Fisher_ker is the pooled
variant, as in tab:selection_statistics (tab_selection_statistics_postcap.py), whose K=200,
sigma=1e-3 cell this grid reproduces.

Usage: python experiments/tab_ksigma_capfix.py
Writes results/paper_II/tables/tab_ksigma_capfix.csv
"""
from pathlib import Path
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / 'results' / 'filtration_grid' / 'analysis'
# Both data sets from the 2026-12-24 run with distinct landmarks (fps_dedupe, the default): union-H0 diagrams, cap,
# Ledoit-Wolf rho_Mah. Earlier grids are kept in ksigma_capfix/ (2026-12-13) and ksigma_union/ (2026-12-14).
DIRS = {'mutag': A / 'ksigma_dedupe', 'ptc': A / 'ksigma_dedupe'}
OUT = ROOT / 'results' / 'paper_II' / 'tables' / 'tab_ksigma_capfix.csv'
STATS = ['gamma_over_sqrt_K', 'fisher_kernel_pooled', 'rho_mahalanobis', 'tau_hat', 'rho_nu_hat']


def spear(g, col):
    g = g[[col, 'wlk_acc']].dropna()
    if len(g) < 3 or g[col].nunique() < 2:
        return float('nan')
    return float(spearmanr(g[col], g['wlk_acc'])[0])


rows = []
for ds in ('mutag', 'ptc'):
    for K in (100, 200, 500):
        for s in ('1e-4', '1e-3', '1e-2'):
            fs = sorted(DIRS[ds].glob(f'gamma_filt_{ds}_K{K}_sig{s}_seed*.csv'))
            df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
            g = df.groupby('filt')[STATS + ['wlk_acc']].mean()
            rows.append(dict(dataset=ds.upper(), K=K, sigma=s, n_seed_files=len(fs),
                             n_filt=int(g['wlk_acc'].notna().sum()),
                             **{c: spear(g, c) for c in STATS}))
t = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
t.to_csv(OUT, index=False)
print(t.round(2).to_string(index=False))
