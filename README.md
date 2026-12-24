# place-palace

Reproduction code for the PLACE / PALACE paper pair on certified
classification of persistence diagrams.

**Version 2.0.0-rc5 (2026-12-24).** The code implements the paper's
definitions exactly (radius cap, bottleneck-metric FPS, one separation
scale tau, admissibility), the Orbit5k scripts keep the radius cap, every
full-diagram bottleneck distance is exact (Hera), graph diagram caches
are versioned by code and library (rc3: two diagram modes had shared one
cache name), and every PALACE table was re-run from this code (rc4: the
H0 joint-feature task fits its landmarks per training fold, and the
certificate-bound and domain-inflation scripts use the capped
configuration; rc5: class-aware FPS places distinct landmarks, so `K`
is a budget, and the graph tables were re-run). See
[`CHANGELOG.md`](CHANGELOG.md) for each correction, its paper reference
and its measured consequence. Numbers published before 2026-11-08
reproduce only with the v1 code (commit `922c9d7`).

## Papers

- **PLACE** — *A Closed-Form Persistence-Landmark Pipeline for
  Certified Point-Cloud and Graph Classification.* Majhi, Mitra,
  Virk, Bagchi. arXiv:[2605.02836](https://arxiv.org/abs/2605.02836).
  Uniform-grid landmark placement; pairwise certificate
  $\lambda(\nu)\,d_\mathcal{B}(A,B)$. `embedding.make_landmark_grid(max_landmarks=...)`
  keeps a random subset of the lattice when it is larger than `max_landmarks`; the
  paper's $G_R$ has no subsampling.
- **PALACE** — *A Closed-Form Adaptive-Landmark Kernel for Certified
  Point-Cloud and Graph Classification.* Majhi, Mitra, Virk, Bagchi.
  arXiv:[2605.04046](https://arxiv.org/abs/2605.04046). Class-aware FPS placement with the diagonal-clearance
  cap $r_k \le d_\mathcal{B}(p_k,\Delta)$; per-prediction agreement
  diagnostic $r_m < \tfrac14\widehat\Delta$; closed-form
  kernel-Mahalanobis filtration selector.

The code targets the **revised** PALACE manuscript, which is not on arXiv
yet. arXiv v1 of 2605.04046 has neither the radius cap nor the
$\tfrac14\widehat\Delta$ threshold, and some tables and labels in the map
below (`nu_coherence_pii`, `cor32_regularity`, `fps_radius_ablation`,
`h0_joint_feature`, `eq:db_single`) are not in it.

## Quick start

```bash
pip install -r requirements.txt
python experiments/test_paper2_definitions.py      # code vs. definitions, T1-T12 (~3 min, see below)
python experiments/exp_reproduce_orbit5k_90.py     # PALACE Orbit5k reference configuration (89.22 +/- 1.00)
python experiments/exp_orbit5k_push92.py           # PALACE Orbit5k sweep; headline cell 91.1 +/- 1.2
python experiments/full_selector_hierarchy.py      # selector validation across 10 datasets
```

### Definition test suite

`experiments/test_paper2_definitions.py` checks the implemented objects
against the paper's definitions and theorems, and prints the measured
size of any gap:

| Test | Checks |
|------|--------|
| T1 | `embed` $= 2^{-3/2}\,w_k\,\varphi_k$ and `rho_nu` $= 2^{-3/2}\,\tau\,w_{\min}/4$ (the implementation's normalisation, documented in `embedding/nonuniform.py`) |
| T2 | `utils.bottleneck.d_B1_batch` $=$ `eq:db_single` (brute force) |
| T3 | Lemma lip_coord: $\lvert\varphi(x)-\varphi(y)\rvert \le d_\mathcal{B}(x,y)$ |
| T4 | the cap $r_k \le d_\mathcal{B}(p_k,\Delta)$ of `eq:config_def` on the paper's run configurations (and the legacy violation rate with `enforce_cap=False`) |
| T5 | `eq:upper_distortion` holds under the cap; constructive failure without it |
| T6 | `farthest_point_sampling` runs in the metric of `eq:db_single` (`eq:fps_rule`) |
| T7 | `lebesgue_number` $=$ `eq:lebesgue`; `is_admissible` $=$ `def:sep_radius` (i)+(ii); `uncovered_support` (support points outside every ball) $=$ brute force, and its value on the run configurations |
| T8 | Theorem nu_rho on real cross-class pairs with exact (Hera) $d_\mathcal{B}$; the audit script's qualification against it |
| T9 | the three certificate radii in `grid_common` / `recompute_cert_firing_quarter` equal the paper's formulas |
| T10 | one implementation of the radius rule (`nonuniform.clip_and_cap`), called by all seven scripts that rebuild radii; the cap holds at run time |
| T11 | `analyze_gamma_filt.kernel_mahalanobis` $=$ `def:kernel_mah` with scikit-learn's Ledoit-Wolf covariance |
| T12 | class-aware FPS places distinct landmarks (MUTAG degree at K = 200: 5 landmarks, all distinct; the old behaviour, `fps_dedupe=False`, gives 5 distinct of 200) |

Run it from the repository root:

```bash
python experiments/test_paper2_definitions.py
```

It needs the MUTAG degree + HKS diagram caches (built on first use from
the TU download, as `data/diagrams/MUTAG_{degree,hks_t10}_H0H1_union_<tag>.pkl`) and one
Orbit5k top-50 cache (`data/cache/orbit5k_alpha_H1_top50.pkl`, built by
`experiments/exp_orbit5k_push92.py` or `experiments/exp_orbit5k_best.py`);
it exits 1 on any FAIL. The
log of the run behind the current version is
`results/test_paper2_definitions_2026-12-24.txt` (ALL PASS).

## Reproduction map (PALACE, current version)

Scripts run from the repository root and write under `results/`. The
result files listed are the ones behind the tables (per-fold where the
table reports a mean); they are tracked in this repository.

| Table / figure | Script | Results file(s) |
|----------------|--------|-----------------|
| Tab. `push92`, `qtune` (Orbit5k sweep, 3 seeds x 10 folds; headline cell 91.1 +/- 1.2, sweep max 91.14 +/- 1.22) | `experiments/exp_orbit5k_push92.py` (`PUSH92_SEEDS=42,43,44`; per-configuration runs merged by `experiments/push92_merge.py capfix`) | `results/orbit5k_final_sweep/push92_capfix.csv`, `push92_folds_capfix.csv` |
| Tab. `palace_headline` (reference configuration, 89.22 +/- 1.00) | `experiments/exp_reproduce_orbit5k_90.py` | `results/orbit5k_reproduce_90_capfix.txt` |
| Tab. `orbit_sweep` (landmark budget K) | `experiments/exp_orbit5k_ksweep_capped.py` (`ORBIT_KSWEEP_K=<K>`) | `results/orbit5k_ksweep_capped/ksweep_K<K>.csv` |
| Tab. `orbit_same_classifier` (PI and landscapes through PALACE's classifiers) | `experiments/exp_orbit5k_same_classifier.py` (`SAME_METHOD=palace\|pi\|pi_wide\|landscape`, `SAME_SEED`) | `results/orbit5k_same_classifier/<method>_seed<seed>.csv` |
| Tab. `alpha_gamma` and the K axis | `experiments/exp_palace_gamma_consolidate.py` | `results/orbit5k_gamma_consolidate.csv`, `results/orbit5k_gamma_consolidate_capfix.txt` |
| sigma axis (Sec. 6.1 text) | `experiments/exp_palace_gamma_sigma.py` | `results/orbit5k_gamma_sigma_sweep.csv`, `results/orbit5k_gamma_sigma_capfix.txt` |
| Tab. `filtration_gamma` | `experiments/exp_orbit5k_filt_sweep.py` | `results/orbit5k_filt_sweep/summary.csv`, `<config>/svm_wlk.csv`, `results/orbit5k_filt_sweep_capfix.txt` |
| Kernel and classifier comparison | `experiments/exp_palace_kernel_comparison.py` | `results/orbit5k_kernel_comparison_nonuniform.csv`, `results/orbit5k_kernel_comparison_capfix.txt` |
| Tab. `graph_comparison` (all ten sets, FPS budget K = 200 with distinct landmarks, alpha = 0.75, cap; rho-Mah (Ledoit-Wolf, `recompute_rho_mah.py`) and nested-CV selectors; 5 seeds x 10 folds; selection over 45 filtrations on COX2, DHFR, MUTAG, PTC, 14 on NCI1, NCI109, 15 on PROTEINS, DD, 54 on IMDB-B, IMDB-M) | `experiments/analyze_gamma_filt.py` per (dataset, seed, fold) -> `experiments/merge_seed_files.py` -> `experiments/exp_outer_test_selected_filt.py` | `results/filtration_grid/analysis/outer_test_selected_<ds>.csv` (per fold), `gamma_filt_<ds>_with_mah_seed*_part*.csv` (selector statistics per fold), `gamma_filt_<ds>[_full46]_with_mah.csv` (merged), `results/rerun_outer_test_<DS>.txt` |
| Tab. `graph_comparison` (PI-GIN column) | `experiments/exp_tda_gnn_baseline_pii.py`, `embedding/pi_gin.py` | `results/paper_II/tables/tda_gnn_baseline.csv` |
| Tab. `certificate_firing` (valid vs plug-in radii on the FPS embedding, sample-split; 0/11) | `experiments/cert_firing_valid_fps.py --dataset <DS>` | `results/paper_II/cert_firing_valid_fps_<DS>.csv` (one row per seed x fold), `.txt` (summary) |
| Preprint's plug-in firing table (uniform-grid embedding, "3 of 11"); kept for the comparison in Sec. 5 | `experiments/recompute_cert_firing_quarter.py` (needs the v1 grid records `results/filtration_grid/*_records_newweights.csv` and `analysis/full46_newweights/mahalanobis_*.csv`, not shipped; produced by `experiments/exp_grid_*.py`) | — |
| Tab. `nu_coherence_pii` (exact $d_\mathcal{B}$ by Hera, one tau) | `experiments/audit_nu_coherence_pii.py` | `results/paper_II/tables/tab_nu_coherence_pii.csv` (v1: `tab_nu_coherence_pii_legacy.csv`) |
| Tab. `cor32_regularity` | `experiments/audit_cor32_regularity.py` | `results/paper_II/tables/tab_cor32_regularity.csv`, `results/rerun_audit_cor32_regularity.txt` |
| Tab. `fps_radius_ablation` (alpha moves accuracy by at most 1.4 pp on the four audited graph sets) | `experiments/exp_fps_radius_ablation_pii.py` | `results/paper_II/tables/fps_radius_ablation.csv` (pre-cap run: `fps_radius_ablation_precap.csv`), `results/rerun_exp_fps_radius_ablation_pii.txt` |
| Tab. `certificate_bound_audit` | `experiments/exp_certificate_bound_audit.py` | `results/paper_II/certificate_bound_audit.csv`, `results/rerun_exp_certificate_bound_audit.txt` |
| Non-interference audit | `experiments/exp_noninterference_audit.py` | `results/paper_II/noninterference_audit.csv`, `results/rerun_exp_noninterference_audit.txt` |
| Tab. `domain_inflation` | `experiments/exp_domain_inflation.py` | `results/rerun_exp_domain_inflation.txt` |
| Tab. `h0_joint_feature` | `experiments/exp_pv_joint_feature.py` | `results/rerun_exp_pv_joint_feature.txt` |
| Ledoit-Wolf Mahalanobis distance on explicit features (v1 study on the uniform grid; not behind a current table) | `experiments/analyze_mahalanobis.py` | — |
| Uncovered support of the audit configurations (Remark fps_practical) | `experiments/report_uncovered_support.py` | `results/uncovered_support_2026-12-20.txt` |
| Code-vs-definitions tests | `experiments/test_paper2_definitions.py` | `results/test_paper2_definitions_2026-12-24.txt` |
| Tab. `selection_statistics` (selector ranks, post-cap graph run) | `experiments/tab_selection_statistics_postcap.py` (selectors computed by `experiments/analyze_gamma_filt.py`; `experiments/full_selector_hierarchy.py` for all five selectors) | `results/paper_II/tables/tab_selection_statistics_postcap.{csv,tex}` |
| Tab. `ksigma_sensitivity` (MUTAG, PTC; 3 x 3 (K, sigma) grid) | `experiments/analyze_gamma_filt.py --K <K> --sigma <s>` per cell, aggregated by `experiments/tab_ksigma_capfix.py` | `results/filtration_grid/analysis/ksigma_dedupe/`, `results/paper_II/tables/tab_ksigma_capfix.csv` |
| Duplicate-landmark measurement (before/after `fps_dedupe`) | `experiments/count_landmark_twins.py`, `experiments/compare_dedupe.py` | `results/filtration_grid/analysis/dedupe/twins_<ds>.csv`, `results/paper_II/dedupe_comparison.txt`; the pre-rc5 graph runs are kept in `results/filtration_grid/analysis/pre_dedupe/` |
| Bottleneck-distance check (GUDHI vs Hera vs brute force) | `experiments/check_bottleneck_exact.py` | — |
| Orbit5k headline grid | `experiments/exp_orbit5k_best.py` | — |
| $\hat\gamma$ kernel-margin sanity | `experiments/exp_palace_gamma_sanity.py` | — |
| PALACE vs landscape MMD power | `experiments/exp_palace_vs_landscape_power.py` | — |
| Sec. 6.2 small-$K$ MUTAG sweep | `experiments/exp_mutag_smallK.py` | — |

Everything in the map is from the v2 code with the radius cap enforced.
The graph tables use union-H0 diagrams (sub- and superlevel H0 plus
sublevel H1). Cache files are named
`data/diagrams/<ds>_<filt>_H0H1_union_<tag>.pkl`, the tag hashing the
graph-diagram code and the networkx / gudhi / GraphRicciCurvature
versions; `results/diagram_cache_manifest_sha256.txt` lists the files
behind the tables. Build them with `experiments/build_graph_caches.py`.

### Cluster drivers

`experiments/cluster/` holds the SLURM array scripts of the re-run
(`wave_q.sbatch`, `wave_q3.sbatch`, `wave_q2b_outer.sbatch`,
`wave_r.sbatch`, `wave_jmlr.sbatch` for the rc2 re-runs and
`wave_graph.sbatch` for the rc3 graph re-run, `wave_lw.sbatch` for rc4's rho-Mah recompute, `wave_dedupe.sbatch` and `wave_graph.sbatch` for rc5's re-runs with distinct landmarks; account and
mail address redacted). They assume the
private repository's layout (`cluster/` at the root, `PLEB_HOME`, a
conda environment `pleb-env`); adapt the paths to run them here. The
header comments give the exact task-to-script mapping and submit lines.

### Paper I (PLACE) rows, unchanged

| Table / Figure | Script |
|----------------|--------|
| Paper I Tab. `certificate_bound_audit` | `experiments/exp_pi_certificate_bound_audit.py` |
| Paper I Tab. `coherence_audit` | `experiments/exp_pi_coherence_audit.py` |
| Paper I Tab. `cert_firing` | `experiments/regen_cert_firing_table_honest.py` |
| Paper I honest per-fold firing (Rem. 5.3) | `experiments/recompute_cert_firing_honest_perfold.py` |
| Paper I Rem. 5.2 stable-rank audit | `experiments/audit_stable_rank_HW.py` |
| Paper I Tab. `exp1` closed-form Mah selector | `experiments/selector_ablation_committed.py` |
| Paper I Sec. 6 Ballester--Rieck VR demo | `experiments/exp_ballester_rieck_demo.py` |
| Paper I Figs. `intro_pd` / `orbits` | `figures/mutag_graph_to_diagram.pdf`, `figures/orbit5k_examples.pdf` |
| Graph grids (v1 uniform-grid lower block; superseded by the FPS outer test above) | `experiments/exp_grid_{proteins,imdbb,imdbm,nci109}.py`, `experiments/cluster_graph_classifiers.py`, `experiments/aggregate_certificate_firing.py` |

## Data

Datasets download on first use (TU Dortmund sets into `data/raw/`,
processed into `data/processed/`; Orbit5k is generated). Diagram caches
are written under `data/` and are not tracked. Intermediate embedding
caches land under `results/` next to the tracked result files.

## Citation

See [`CITATION.cff`](CITATION.cff) for machine-readable metadata.

## License

MIT — see [`LICENSE`](LICENSE).
