"""Graph table and selection statistics with class-aware FPS as it was before 2026-12-24
(results/filtration_grid/analysis/pre_dedupe/) and with fps_dedupe=True, now the default and the canonical
run (results/filtration_grid/analysis/; produced by cluster/wave_dedupe.sbatch into analysis/dedupe/ and
promoted on 2026-12-24).

    python experiments/compare_dedupe.py > results/paper_II/dedupe_comparison.txt
"""
import sys; sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from experiments.analyze_gamma_filt import OUT_DIR
from experiments.exp_outer_test_selected_filt import _ANALYSIS_CSV

DS = ['COX2', 'DHFR', 'MUTAG', 'NCI1', 'PTC', 'PROTEINS', 'DD', 'IMDB-B', 'IMDB-M', 'NCI109']
OLD = OUT_DIR / 'pre_dedupe'; NEW = OUT_DIR
STATS = ['gamma_over_sqrt_K', 'fisher_kernel_pooled', 'rho_mahalanobis']
print('Graph table, outer-fold test accuracy (mean +/- sample s.d., 50 folds): as is -> dedupe')
for ds in DS:
    o = pd.read_csv(OLD / f'outer_test_selected_{ds.lower()}.csv'); n = pd.read_csv(NEW / f'outer_test_selected_{ds.lower()}.csv')
    cells = []
    for sel, name in (('mah', 'Mah'), ('innercv', 'CV')):
        a = o[o.selector == sel].sort_values(['seed', 'fold']); b = n[n.selector == sel].sort_values(['seed', 'fold'])
        d = 100 * (b.test_acc.values - a.test_acc.values)
        cells.append(f"{name} {100*a.test_acc.mean():.1f}+/-{100*a.test_acc.std():.1f} -> {100*b.test_acc.mean():.1f}+/-{100*b.test_acc.std():.1f}"
                     f" (paired diff {d.mean():+.2f}, picks changed {int((a.filt.values != b.filt.values).sum())}/50)")
    print(f'{ds:8s} ' + ' | '.join(cells))
print('\nSelection statistics, Spearman rho vs inner-CV accuracy across filtrations: as is -> dedupe')
for ds in DS:
    r = []
    for d in (OLD, NEW):
        g = pd.read_csv(d / _ANALYSIS_CSV[ds]).groupby('filt').mean(numeric_only=True).dropna(subset=['wlk_acc'])
        r.append([spearmanr(g[s], g.wlk_acc, nan_policy='omit')[0] for s in STATS])
    print(f'{ds:8s} ' + '  '.join(f'{s}: {a:+.2f} -> {b:+.2f}' for s, a, b in zip(['gamma/sqrtK', 'Fisher', 'rho_Mah'], *r)))
print('\nDuplicate landmarks (twins_<ds>.csv): share of configurations with twins, mean twins / lowered radii of 200')
for ds in DS:
    t = pd.read_csv(OUT_DIR / 'dedupe' / f'twins_{ds.lower()}.csv')
    print(f"{ds:8s} {(t.asis_twins > 0).mean():6.1%}  twins {t.asis_twins.mean():5.1f}  lowered {t.asis_lowered.mean():5.1f}"
          f"  max lowered {int(t.asis_lowered.max()):3d} ({t.loc[t.asis_lowered.idxmax(), 'filt']})"
          f"  dedupe K {int(t.dedupe_K.min())}-{int(t.dedupe_K.max())}"
          + (f"  ({int(t.asis_K.isna().sum() + (t.asis_K == 0).sum())} configurations with no landmark)" if (t.asis_K.isna() | (t.asis_K == 0)).any() else ""))
