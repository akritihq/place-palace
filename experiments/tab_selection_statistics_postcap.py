"""tab:selection_statistics from the post-cap filtration analysis (cap enforced, FPS in d_B,
5 seeds x 10 folds; the run whose per-fold picks feed tab:graph_comparison).

Per data set: mean of each statistic and of wlk_acc (inner 5-fold CV accuracy on the training
fold) per filtration, then Spearman across filtrations, as results/paper_II/agg_paper2.py.
Columns: gamma_over_sqrt_K, fisher_kernel_pooled (Definition kernel_fisher, pooled denominator),
rho_mahalanobis.  The data-level rankers tau_hat / rho_nu_hat are not reported: they were
computed with gudhi.bottleneck_distance (see notes/paper-II-gudhi-bottleneck-2026-12-11.md).

Usage: python experiments/tab_selection_statistics_postcap.py
Writes results/paper_II/tables/tab_selection_statistics_postcap.{csv,tex}
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / 'results' / 'filtration_grid' / 'analysis'
OUT = ROOT / 'results' / 'paper_II' / 'tables'
CSV = [('COX2', 'gamma_filt_cox2_full46_with_mah'), ('DHFR', 'gamma_filt_dhfr_full46_with_mah'),
       ('MUTAG', 'gamma_filt_mutag_full46_with_mah'), ('NCI1', 'gamma_filt_nci1_with_mah'),
       ('PTC', 'gamma_filt_ptc_full46_with_mah'), ('PROTEINS', 'gamma_filt_proteins_with_mah'),
       ('DD', 'gamma_filt_dd_with_mah'), ('IMDB-B', 'gamma_filt_imdb-b_with_mah'),
       ('IMDB-M', 'gamma_filt_imdb-m_with_mah'), ('NCI109', 'gamma_filt_nci109_with_mah')]
STATS = ['gamma_over_sqrt_K', 'fisher_kernel_pooled', 'rho_mahalanobis']


def main():
    rows = []
    for ds, stem in CSV:
        g = pd.read_csv(ANALYSIS / f'{stem}.csv').groupby('filt').mean(numeric_only=True)
        g = g.dropna(subset=['wlk_acc'])
        r = dict(dataset=ds, n_filt=len(g))
        for s in STATS:
            sub = g.dropna(subset=[s])
            r[s] = float(spearmanr(sub[s], sub['wlk_acc'])[0])
            r[s + '_p'] = float(spearmanr(sub[s], sub['wlk_acc'])[1])
        rows.append(r)
    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / 'tab_selection_statistics_postcap.csv', index=False)
    lines = []
    for i, r in t.iterrows():
        vals = [r[s] for s in STATS]
        best = max(vals)
        cells = [(r'$\mathbf{%+.2f}$' if v == best and v > 0 else r'$%+.2f$') % v for v in vals]
        lines.append(f"{r.dataset:8s} & ${r.n_filt}$ && " + ' & '.join(cells) + r' \\')
        if r.dataset == 'PTC':
            lines.append(r'\midrule')
    (OUT / 'tab_selection_statistics_postcap.tex').write_text('\n'.join(lines) + '\n')
    print(t.round(3).to_string(index=False))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
