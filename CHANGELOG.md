# Changelog

## v2.0.0-rc5 (2026-12-24)

### Correction: duplicate landmarks in class-aware FPS

Reported by A. D. Silberman on pull request #2. `init_nonuniform_from_data` ran farthest-point sampling on
each class separately and stacked the picks without removing repeats; a point in two classes' supports could
be picked twice, and a class with fewer distinct points than its share of the budget repeated its own picks.
A repeated landmark has d_NN = 0, so its radius fell to the lower clip tau/2 whatever alpha was, and its
coordinate entered the additive kernel with multiplicity. At the graph-table settings (K = 200, alpha = 0.75)
68% (IMDB-B) to 99.9% (PTC) of configurations had repeats, about half of the 200 landmarks on the molecular
sets; degree diagrams on MUTAG have 5 distinct points. Orbit5k is not affected (no repeats at any budget
used), so no Orbit5k number changes.

1. `fps_dedupe` (default on; `PLEB_FPS_DEDUPE=0` restores the old behaviour): a class skips positions an
   earlier class holds and stops when it has no new distinct point. The number of landmarks is
   min(K, distinct training points): `K` is a budget. New test T12.
2. `count_landmark_twins.py` and `compare_dedupe.py` measure the change; `merge_seed_files.py --dir` and
   `exp_outer_test_selected_filt.py --analysis-dir` take the analysis directory.

### Re-runs (5 seeds x 10 folds; previous runs kept in `results/filtration_grid/analysis/pre_dedupe/`)

- **Graph table.** Every cell moves by at most 1.3 points (paired mean over 50 folds); the rho-Mah column by at
  most 0.8. rho-Mah / nested CV: COX2 79.6 / 79.3, DHFR 76.2 / 80.1, MUTAG 85.4 / 86.5, NCI1 71.1 / 70.6,
  PTC 61.3 / 55.7, PROTEINS 70.6 / 70.0, DD 76.1 / 75.5, IMDB-B 65.9 / 65.1, IMDB-M 42.7 / 43.3,
  NCI109 71.1 / 70.7. Mean landmarks placed at K = 200: 106-120 on the six molecular sets, 158-167 on
  PROTEINS and DD, 194-196 on IMDB-B/M.
- **Selection statistics.** rho-Mah changes little (+0.50 to +0.94, strongest on 7 of 10 sets). The two
  simpler rankers change a lot on the chemical sets: COX2 Fisher -0.52 -> -0.13 and gamma/sqrt K
  -0.43 -> -0.09; MUTAG gamma/sqrt K -0.73 -> -0.29; NCI1 and NCI109 gamma/sqrt K turn positive. The earlier
  "Fisher inverts on COX2" and "gamma/sqrt K negative on four of five chemical sets" came from the repeated
  coordinates and are withdrawn. `results/paper_II/dedupe_comparison.txt` has the full before/after.
- **(K, sigma) grid** (`ksigma_dedupe/`): rho-Mah and Fisher positive in all 18 cells.
- **Certificate firing** (10 graph sets): still 0 of 11; ratios move by a few percent (IMDB-M most:
  controlled radius 936x -> 684x the threshold).
- **Audits.** Certificate bound: holds on 100% of pairs, median 11-19x the floor. Cor. 3.2 regularity: PTC
  changes most (worst-case ratio 3.6e7; the variance-aware form fails by 147x, was 2.5x). Radius ablation:
  alpha now moves accuracy by 1.41 pp on PTC and 0.53 pp on MUTAG, so "alpha is immaterial under the cap on
  the graph sets" is withdrawn in favour of the measured effect. nu-coherence, non-interference and the H0
  tables are unchanged.

Test log: `results/test_paper2_definitions_2026-12-24.txt` (T1-T12, ALL PASS). Cluster paths in the
`rerun_outer_test_*.txt` logs inherited from rc4 are replaced by `<PLEB_HOME>`.

## v2.0.0-rc4 (2026-12-20)

Corrections from A. D. Silberman's reviews of rc1 (pull request #1, 2026-11-20 and 2026-12-20).

### Corrections

1. **H0 joint-feature task: label leakage.** `exp_pv_joint_feature.py` fitted the class-aware
   landmarks, tau and the frame size once, on all 240 diagrams and their labels, and split into
   folds afterwards. They are now fitted on the training part of each fold.
2. **Certificate-bound audit.** `exp_certificate_bound_audit.py` had its own FPS (via-diagonal cost
   summed, the bug of rc1 item 2), its own coordinate function (d_inf in place of d_B), and radii
   with neither the clip nor the cap. It now uses `init_nonuniform_from_data` and `hard_coords`;
   landmarks are class-aware, as in the method.
3. **Domain inflation.** `exp_domain_inflation.py` now applies the cap to both placements. The rc1
   statement "Domain inflation identical to v1" described an uncapped run.
4. **Uncovered support.** Under the cap some support points, mostly near the diagonal, lie outside
   every ball: phi_k(x) = 0 for all k, so they contribute nothing to the embedding, and
   lambda_0 is exactly 0. The deployed configurations therefore fail the covering premise of
   `def:sep_radius`, not only condition (i). Theorem nu_rho does not assume admissibility and is
   unaffected. New `NonUniformEmbedding.uncovered_support`; `admissibility()` and T7 report it.
   T7 gains a case with lambda_0 > 0 (T7a compared 0 with 0), and T7b no longer prints a stale
   message.
5. **Filtration pools.** The graph table's selectors rank the filtrations in each statistics file:
   45 on COX2, DHFR, MUTAG and PTC (the files are named `full46`), 14 on NCI1 and NCI109, 15 on
   PROTEINS and DD, 54 on IMDB-B and IMDB-M. The code comment said "full pool"; the script now
   prints the number ranked. No number changes.
6. PALACE's title in the README and `CITATION.cff` is now that of arXiv:2605.04046, and the README
   says which manuscript version the code targets.
7. **The rho-Mah selector is the paper's.** `analyze_gamma_filt.kernel_mahalanobis` regularized the
   pooled within-class scatter with a fixed ridge, 0.1 tr(N)/n, on the expansion coefficients
   (kept as `kernel_mahalanobis_ridge`). `def:kernel_mah` defines the Ledoit-Wolf covariance on the
   span V_m of the training images, with the shrinkage estimated from the data; the function now
   computes that, and test T11 checks it against `sklearn.covariance.LedoitWolf`. New
   `recompute_rho_mah.py` replaced the column in the stored statistics files, refusing any row whose
   stored gamma-hat it could not reproduce (Pegasus run, `cluster/wave_lw.sbatch`; every row
   reproduced). The files keep the old values as `rho_mahalanobis_ridge` and add `lw_shrinkage`.
   `merge_seed_files.py` refuses to rebuild them from the per-seed files, which still hold the old
   column.
8. `analyze_mahalanobis.py` is now shipped: the Ledoit-Wolf distance on explicit features, from the v1
   selection study on the uniform grid. No current table uses it.

### Further corrections (2026-12-22, from A. D. Silberman's review of rc4 on #2)

9. **One implementation of the radius rule.** `nonuniform.clip_and_cap` (clip to [tau/2, 4 tau], then the
   cap) and `nonuniform.nn_radii` (alpha times the nearest-landmark distance, then `clip_and_cap`) replace
   the copies in `init_nonuniform_from_data`, `init_nonuniform_class_weighted` and the seven scripts that
   rebuild radii (push92, reproduce_90, domain inflation, kernel comparison, filtration sweep, gamma
   consolidate, gamma sigma). The radii are bit-for-bit identical to before in all nine. T10 now checks
   that all seven scripts call `nn_radii` and that the cap holds at run time (it covered two of the seven
   before), and it scans the source for another copy of the rule. The scan finds the one-line form
   `np.clip(... tau ...)` only: a call split over lines, `np.minimum(np.maximum(...))` or `.clip(...)`
   would pass it, so the run-time checks are the safeguard.
10. `init_nonuniform_class_weighted` stores `tau`, `alpha`, `cap_enforced` and the training support, as
    `init_nonuniform_from_data` does, so `admissibility()` runs on its output. Nothing calls it.
11. The docstring of `embedding.make_landmark_grid` says that `max_landmarks` keeps a random subset of the
    lattice, which PLACE's definition of G_R does not do (this predates rc1).
12. The H0 joint-feature task and domain inflation report the sample standard deviation of the folds;
    they reported the population one. (This entry first said every other table had used the sample s.d.
    since rc2; five Orbit5k scripts had not, item 14.)
13. Recorded here, no code change: the reference configuration's gamma-hat is 0.0898 (gamma-hat/sqrt K =
    0.00449, K = 400) under the cap, from rc2 on; rc1, uncapped, had 0.368, and arXiv v1 0.246. The paper
    uses the capped value. `results/orbit5k_reproduce_90_capfix.txt` still prints "(paper: 90.4 +/- 1.1%)",
    a label from before the script's print was changed to 89.2; the numbers in that log are current.
14. **Sample s.d. in five more Orbit5k scripts**: `exp_reproduce_orbit5k_90.py` (reference configuration),
    `exp_palace_kernel_comparison.py`, `exp_palace_gamma_sigma.py`, `exp_orbit5k_filt_sweep.py` and
    `exp_palace_gamma_consolidate.py` reported the population s.d. of their ten folds; they now report the
    sample s.d., as `exp_orbit5k_push92.py` has since rc2 (its progress print is aligned too). The stored
    results were converted without re-running: each is the s.d. of one seed's ten folds, so the sample
    value is the population value times sqrt(10/9). The filtration sweep's summary was recomputed from its
    per-fold files instead, and the reference configuration's from the per-fold accuracies in its log,
    with the same result. The means do not change; the reference configuration is 89.22 +/- 1.00 (was
    +/- 0.95). The run logs (`results/*_capfix.txt`) are left as printed. Not changed: the Paper I scripts
    `selector_ablation_committed.py` and `exp_ballester_rieck_demo.py` (population s.d., behind the
    published Paper I tables) and `exp_palace_gamma_sanity.py` (behind no table).

### Re-runs

- **Sample s.d.** (item 12): H0 joint-feature task alpha 98.8 +/- 1.9 (was +/- 1.7), density 75.0 +/- 5.7
  (+/- 5.1), concatenation 100.0 +/- 0.0. Domain inflation: FPS 94.8 +/- 2.5 at every offset (+/- 2.4);
  uniform grid 94.8 +/- 2.2, 66.5 +/- 3.2, 32.2 +/- 1.8 at offsets 1-3. Means unchanged.

- **rho-Mah selector** (item 7): the pick changes on DHFR (41 of 50 folds), PTC (39), DD and IMDB-M
  (33 each), IMDB-B (8) and MUTAG (3), and nowhere else. Graph table, rho-Mah column: DHFR 76.0 +/- 4.7
  (was 75.7), MUTAG 84.7 +/- 7.6 (84.9), PTC 61.2 +/- 9.5 (60.2), DD 76.0 +/- 3.2 (75.8), IMDB-B
  65.9 +/- 4.6 (65.5), IMDB-M 43.0 +/- 3.6 (43.2). Selection statistics: rho-Mah is positive on all ten
  sets (+0.54 to +0.96) and the strongest of the three rankers on seven (was nine): Fisher_ker is
  stronger on PROTEINS and IMDB-B. (K, sigma) grid: rho-Mah positive in all 18 cells (was 17).

- **H0 joint-feature task** (4 classes, 5 folds, seed 42): alpha 98.8 +/- 1.7 (was 98.8 +/- 2.5),
  density 75.0 +/- 5.1 (was 73.3 +/- 4.0), concatenation 100.0 +/- 0.0 (was 99.2 +/- 1.7). The
  leak had not raised the accuracies.
- **Certificate-bound audit:** the bound holds on 100% of the qualifying pairs on all four sets (was
  99.9% on DHFR). Ratio p50 / min: MUTAG 8.41 / 1.50, PTC 8.63 / 1.84, COX2 18.58 / 4.06, DHFR
  13.13 / 2.06 (was 11.23 / 3.00, 13.76 / 3.01, 5.16 / 1.47, 3.38 / 0.77).
- **Domain inflation:** FPS placement 94.8 +/- 2.4 at every outlier offset (was 94.5 +/- 3.5); the
  uniform grid falls to chance, 25.0, from offset 4 on (was 48.5 at offsets 4 and 5).
- **Uncovered support on the run configurations (T7):** 0.2% of the support points on MUTAG and 0.4%
  on Orbit5k, at most 0.01% of the total persistence. On the four sets of the nu-coherence audit
  (K = 200, `report_uncovered_support.py`) 0.2-1.2% of the points, at most 0.02% of the persistence,
  with lambda_0 = 0 on each. In the certificate-bound audit (K = 64)
  0.8-3.4% of the points, at most 0.12% of the persistence.

The graph audit and T7 ran with networkx 3.6.1 and gudhi 3.10.1, not the rc3 cluster versions; under
them the rc3 audit script reproduces its table, with DHFR's ratios moving by about 0.05 at most.

### Known, left as is

- The radii use the Chebyshev nearest-neighbour distance among the landmarks. Using d_B instead
  changes none of the 200 radii on the three T7 configurations.
- The "v1 in parentheses" values of rc1's graph table are not the numbers printed in arXiv v1.

## v2.0.0-rc3 (2026-12-16)

### Correction: graph diagram caches

Two diagram modes shared one cache file name. In `utils/persistence.graph_to_persistence` the `union_h0`
branch returns before the `extended` branch, so the graph pipeline's `extended=True, union_h0=True`
(`grid_common.build_graph_diagrams`, used by `analyze_gamma_filt.py`, `exp_outer_test_selected_filt.py`,
`cert_firing_valid_fps.py`) computes the union of sub- and superlevel ordinary H0 plus sublevel H1, not
extended persistence, while the audits' `exp_noninterference_audit.load_combined_diagrams` asked for true
extended persistence. Both were cached as `<ds>_<filt>_H0H1_ext.pkl`, and whichever ran first decided what
every later reader got: in rc2, MUTAG (all filtrations) and NCI109 hks_t10 held extended diagrams, every
other graph cache union-H0. The paper's text described extended persistence. Fixes:

1. Cache file names carry `GRAPH_DIAGRAM_TAG`, a hash of the graph section of `utils/persistence.py` and
   the networkx, gudhi and GraphRicciCurvature versions, and a suffix naming the computed mode (`_union`
   whenever `union_h0`); a JSON sidecar records the inputs; writes are atomic.
2. The pipeline's mode, union-H0, is the method (the convention of Zhao and Wang, 2019); the paper's text
   now describes it, including the pooling of H0 and H1 (and of a multi-descriptor entry's descriptors)
   into one diagram before the top-50 cut. The audits now read the same union-H0 diagrams.
3. `analyze_gamma_filt.py` writes the tag on every row and resumes only from rows under the current tag
   (an older file is moved aside); `merge_seed_files.py` refuses rows under another tag.
4. New `build_graph_caches.py` builds one (dataset, atomic filtration) per task;
   `experiments/cluster/wave_graph.sbatch` is the re-run driver.

### Re-run

The new union-H0 caches equal the rc2 files for every filtration of COX2, DHFR, PTC, NCI1, PROTEINS, DD,
IMDB-B, IMDB-M and NCI109 except hks_t10, so those rows of the graph table are unchanged; MUTAG and NCI109
were re-run (5 seeds x 10 folds), with MUTAG's certificate firing and audits.

- **Graph table:** MUTAG 84.9 +/- 7.4 (rho-Mah) / 87.5 +/- 7.5 (nested CV), was 83.0 / 86.4; NCI109
  71.3 +/- 2.1 / 70.3 +/- 1.9 (unchanged within rounding). MUTAG's pool is 45 filtrations (four
  filtrations gave NaN statistics on its extended diagrams).
- **Selection statistics:** MUTAG -0.73 / +0.31 / +0.65 (gamma/sqrt K, Fisher, rho-Mah); NCI109
  -0.10 / +0.45 / +0.89. rho-Mah remains the strongest ranker on 9 of 10 sets.
- **(K, sigma) grid:** MUTAG cells from `results/filtration_grid/analysis/ksigma_union/`; rho-Mah positive
  in 17 of 18 cells, weak on MUTAG at sigma = 1e-4.
- **MUTAG audits:** certificate firing 0 of 11 (controlled radius 177x the threshold), nu-coherence 100%
  (tau 0.5), cor32 worst-case ratio 55,200x, radius ablation moves 0.53 pp across alpha.
- PI-GIN MUTAG re-run on the union-H0 diagrams: 85.8 +/- 8.2 (was 85.8 +/- 8.5); `tda_gnn_baseline.csv`.

`results/diagram_cache_manifest_sha256.txt` lists the rc3 caches (the rc2 list is kept as
`diagram_cache_manifest_rc2_sha256.txt`). Test log: `results/test_paper2_definitions_2026-12-16.txt`.

## v2.0.0-rc2 (2026-12-13)

Two more defects, both found after rc1, and the re-runs that follow from them. Paper
references are to the JMLR version of the PALACE manuscript.

### Corrections

1. **The Orbit5k scripts now keep the clearance cap.** `init_nonuniform_from_data` enforces
   r_k <= d_B(p_k, Delta) (rc1, item 1), but `exp_orbit5k_push92.py`,
   `exp_reproduce_orbit5k_90.py` and the other Orbit5k scripts rebuild the radii afterwards
   (alpha * d_NN clipped to [tau/2, 4 tau]) and dropped the cap there. Every Orbit5k number
   in rc1 was therefore computed without the cap, including the rc1 statement that the cap
   costs "about half an accuracy point on Orbit5k". The rebuild now re-applies the cap; new
   test T10 checks both scripts (0% of landmarks above d_B(p_k, Delta)).
2. **Exact bottleneck distance via Hera.** `gudhi.bottleneck_distance` returns values that
   are too large on some pairs of small diagrams (GUDHI 3.10-3.13; never too small). One
   instance: A = {(0.0368,0.4049), (0.1255,0.132), (0.0452,0.2186), (0.0379,0.9377)},
   B = {(0.2018,0.6637), (0.567,0.7713), (0.5334,0.5686)}: brute force, Hera and persim give
   0.2740, GUDHI 0.4366. `utils.bottleneck.bottleneck_exact` wraps
   `gudhi.hera.bottleneck_distance(A, B, 0.0)`, and every full-diagram bottleneck distance
   goes through it (`audit_nu_coherence_pii.db_pair`, `analyze_gamma_filt.estimate_tau`,
   tests T5a/T5b/T8, `embedding/embedding.py`). `experiments/check_bottleneck_exact.py`
   compares the routines with brute force over all matchings: on 3,000 random pairs Hera is
   wrong on 0, GUDHI on 11. Effect: `tab_nu_coherence_pii.csv` (PTC pairs examined
   2,050 -> 2,051, 100% coherence unchanged) and the data-level ranker tau-hat of the
   (K, sigma) table. No accuracy and no selector pick uses a bottleneck distance.
3. `exp_fps_radius_ablation_pii.py` overwrites its output instead of appending. rc1's
   `fps_radius_ablation.csv` held a pre-cap run and the post-cap re-run together (rc1 called
   them duplicates). It is now split: `fps_radius_ablation.csv` (post-cap, the paper's table)
   and `fps_radius_ablation_precap.csv`.

### Re-runs (3 seeds x 10 folds unless noted; sample s.d.)

- **Orbit5k headline**: triple_k15_top50, K = 200, alpha = 4.0, LK-q **91.11 +/- 1.16**
  (rc1, uncapped: 90.89 +/- 1.16). Sweep maximum 91.14 +/- 1.22 (triple_k15_top100, K = 300).
  `results/orbit5k_final_sweep/push92_capfix.csv`, `push92_folds_capfix.csv`
  (`push92_merge.py capfix`).
- **Reference configuration** (`tab:palace_headline`; alpha = 1.75, sigma = 1e-3, one seed):
  **89.22 +/- 0.95** (rc1, uncapped: 90.44 +/- 0.87). `results/orbit5k_reproduce_90_capfix.txt`.
- **Landmark budget** (`tab:orbit_sweep`; alpha H0+H1, alpha = 4.0, new script
  `exp_orbit5k_ksweep_capped.py`): 87.0 / 87.7 / 88.5 / 88.4 / 88.4 at K = 50 / 100 / 200 /
  500 / 800. Seed means differ by at most 0.5 pp at every K.
- **alpha, K and sigma axes; filtration sweep; kernel comparison** (one seed, 10 folds):
  `exp_palace_gamma_consolidate.py`, `exp_palace_gamma_sigma.py`,
  `exp_orbit5k_filt_sweep.py`, `exp_palace_kernel_comparison.py`. On Orbit5k alpha is not
  immaterial under the cap (87.3 at alpha = 0.5, 89.2 at 1.75); it is on the graph sets.
- **(K, sigma) sensitivity** (MUTAG, PTC; 5 seeds x 10 folds; the filtration pools of
  `tab:selection_statistics`, whose K = 200, sigma = 1e-3 cell it reproduces):
  `results/filtration_grid/analysis/ksigma_capfix/`, aggregated by `tab_ksigma_capfix.py`
  into `results/paper_II/tables/tab_ksigma_capfix.csv`. rho-Mah is now included.
- **Selection statistics** (`tab:selection_statistics`): regenerated from the post-cap graph
  run by `tab_selection_statistics_postcap.py`; tau-hat columns and `tab:complementarity`
  dropped.
- **New: same-classifier baselines on Orbit5k** (`exp_orbit5k_same_classifier.py`):
  persistence images (two bandwidths) and landscapes of the same diagrams, on the same folds
  and through the same classifiers as PALACE. Landscapes 91.13 (LK) vs PALACE 90.55;
  narrow-bandwidth PI 91.17 with XGBoost. `results/orbit5k_same_classifier/`.

Every PALACE table is now post-cap; the rc1 caveat about seven secondary sweeps no longer
applies. Removed as superseded: `push92_rerun.csv`, `push92_folds_rerun.csv`,
`orbit5k_reproduce_90_rerun.txt` (uncapped), and the v1 `tab_selection_statistics.tex`,
`tab_complementarity.tex`, `tab_ksigma_sensitivity.tex`. Cluster driver:
`experiments/cluster/wave_jmlr.sbatch`. Test log: `results/test_paper2_definitions_2026-12-13.txt`
(T1-T10, ALL PASS).

### Known, left as is

- **Graph diagram caches (corrected 2026-12-15; the original rc2 text blamed networkx versions,
  which is wrong).** Two diagram modes shared one cache file name. In
  `utils/persistence.graph_to_persistence` the `union_h0` branch returns before the `extended`
  branch, so the graph pipeline's `extended=True, union_h0=True` (`grid_common.build_graph_diagrams`)
  computes the union of sub- and superlevel H0 plus sublevel H1, not extended persistence, while
  the audits' `load_combined_diagrams` asked for true extended persistence; both were cached as
  `<ds>_<filt>_H0H1_ext.pkl`, and whichever ran first decided what every later reader got. On the
  shipped cluster caches, MUTAG (and NCI109 hks_t10) hold extended diagrams and COX2, DHFR, PTC,
  NCI1 and the rest of NCI109 hold union-H0 diagrams; every file matches the current code in one
  of the two modes. So the rc2 graph rows mix the two modes, and the audits examine the other
  mode on the four chemical sets. `results/diagram_cache_manifest_sha256.txt` lists those files.
  The fix (version-tagged, mode-correct cache names; audits on the pipeline's union-H0 diagrams;
  the paper's text aligned with union-H0) and the re-run graph tables will ship in the next
  release candidate.
- `exp_palace_true_nfold.py` and `exp_palace_nfold_kernels.py` (not in this repository, not
  cited by the paper) still call `gudhi.bottleneck_distance`.

## v2.0.0-rc1 (2026-11-13)

The code is made to implement the definitions of the PALACE paper (current version),
and every number the paper reports is re-derived from it. A review of 2026-11-08
executed the released code against the paper's definitions (something the earlier
paper-vs-CSV checks had not done) and found the mismatches below; none of them is
visible in classification accuracy, all of them affect the stated guarantees or the
reported numbers. The numbering follows that review. Paper references (`eq:`, `def:`,
`thm:`) are the labels of the current manuscript.

### Corrections to `embedding/nonuniform.py`

1. **The radius cap of `eq:config_def` is now enforced** (finding 1).
   `init_nonuniform_from_data` and `init_nonuniform_class_weighted` apply
   r_k <= d_B(p_k, Delta) after the [tau/2, 4 tau] clip (`enforce_cap=True`, the default).
   Before, the cap was never applied: at K = 200 it was violated by 53.5% of the landmarks
   on MUTAG, 42% on PTC, 21.5% on COX2, 20-21.5% on DHFR, and 18% (alpha filtration) /
   30% (density-k10) on Orbit5k. On the chemical sets every violator sat at the lower clip
   tau/2. Radii exceeded the landmark's diagonal distance by up to 18x, and the upper
   distortion bound `eq:upper_distortion` (whose proof needs phi(Delta) = 0, i.e. the cap)
   failed by 48-165x on a constructed pair. Under the cap the bound holds with a 30x margin
   (test T5a). Measured cost: about half an accuracy point on Orbit5k (Table push92).
   `enforce_cap=False` is kept for the record (test T5b) but does not reproduce v1, see
   item 2.
2. **FPS runs in the bottleneck metric of `eq:db_single`** (finding 6).
   `farthest_point_sampling` and `soft_grad_positions` (plus its gradient branch) use the
   via-diagonal cost max(pers_p, pers_q); v1 used the sum. With the sum, the K = 200
   landmark sets differed from the max-rule greedy that `thm:fps_greedy` is about on
   82/200 (MUTAG), 55 (PTC), 71 (COX2), 103 (DHFR) and 128 (Orbit5k) selections, with a
   2-8% worse true d_B covering radius. **Landmark selections therefore differ from v1
   for every configuration**, and all tables were re-run.
3. **One tau** (finding 3). tau is the median half-persistence of the training points
   (the clip scale of the paper's protocol table). It is stored on the embedding as
   `emb.tau`, together with `emb.alpha`, `emb.cap_enforced` and the training support, and
   every downstream script reuses it. v1 used three different quantities; in particular the
   nu-coherence audit used the median clipped radius, which equals tau/2 exactly on the
   chemical sets (95-100% of radii sat on the lower clip), so its tau, rho_nu = tau/(4 sqrt K)
   and the admissibility verdict differed from the protocol's by 2x.
4. **`admissibility()` / `is_admissible()` implement `def:sep_radius`** (finding 7):
   (i) lambda_0 >= tau/4 and (ii) r_k <= (tau + lambda_0)/2, on the stored training support,
   via `lebesgue_number` (which equals `eq:lebesgue` to machine precision, test T7a). v1's
   `is_admissible` checked min r >= gamma, max r <= 4 tau and rho_nu > gamma, which is not
   the definition and disagreed with it on 4 of 9 (configuration, tau) cases; it was never
   called by an experiment.
5. **The 2^{-n-1/2} normalisation is documented** (finding 5). `embed` returns
   w_k 2^{-n-1/2} phi_{p_k, r_k} and `rho_nu` returns 2^{-n-5/2} tau w_min, a factor that the
   paper's `eq:sum_embed` / `eq:nu_rho_formula` do not carry. The factor is kept (sigma = 1e-3
   is fixed, so removing it would change the kernel, not only the scale) and stated in the
   module docstring; any comparison of a code-scale quantity with a paper-scale constant
   (Lipschitz constant N_max, floor w_k tau/4) must include it. This is where v1's audit floor (item 6) went wrong by 2.83x.

### Corrections to the experiment scripts

6. `audit_nu_coherence_pii.py` (finding 4). Pair qualification d_B(A, B) >= tau now uses the
   exact `gudhi.bottleneck_distance`; v1's `db_pair` had no bijection constraint and a
   sum-via-diagonal cost (median relative error -54% to -97% against the exact value; on
   MUTAG it accepted 4 pairs with d_B < tau and rejected 3016 of 3121 pairs that qualify).
   The floor |Phi_k(A) - Phi_k(B)| >= w_k tau/4 is tested on the paper's scale via the raw
   coordinates (v1 compared code-scale differences with the paper-scale floor: 2.83x too
   strict). The coherence rate stays 100% on every set; the examined/qualifying counts and
   tau change. The v1 table is kept as `tab_nu_coherence_pii_legacy.csv`.
7. Pinelis radius (i) (finding 10). `grid_common.compute_r_m` and
   `recompute_cert_firing_quarter.py` restore the centering factor 2 of the paper's
   2 R sqrt(2 log(2k/delta)/m_min); v1 had R sqrt(2 L/m). 0/11 firing either way.
8. `exp_orbit5k_push92.py` (finding 13). Several outer-CV seeds (`PUSH92_SEEDS`), per-fold
   accuracies written to `push92_folds*.csv`, sample standard deviation (ddof = 1). v1
   reported a population std over the ten folds of a single seed and stored no per-fold
   values. `push92_merge.py` merges per-configuration runs; `PUSH92_CONFIGS` selects cells so
   a sweep can run as short cluster tasks.
9. New `cert_firing_valid_fps.py` (findings 2, 3, 8, 9, 11, 12). The per-prediction
   certificate evaluated on the FPS K = 200 embedding the paper advertises (v1 evaluated it
   on the uniform-grid embedding), with the configuration fitted on a held-out half of each
   training fold so that the theorems' "configuration fixed independently of the sample"
   holds, the exact almost-sure R-bar, tr Sigma_c, a valid empirical-Bernstein covariance
   term, the fold-level condition r < Delta-hat/4, and per-fold records.
10. `analyze_gamma_filt.py` + `merge_seed_files.py` + `exp_outer_test_selected_filt.py`.
    The graph table is recomputed as outer-fold test accuracy at the selected filtration for
    all ten sets on the FPS embedding (v1's lower block PROTEINS/DD/IMDB-B/IMDB-M/NCI109 came
    from the uniform grid). DD attribution fixed (finding 8): v1's "DD fires at 100% of 50
    splits at the rho-Mah-selected filtration" was evaluated at a runner-up filtration on 42
    of the 50 folds because the selector's true pick had no certificate records; PROTEINS
    agreed with the true pick on 0/50 folds, IMDB-B 40%, IMDB-M 36%.
11. New `test_paper2_definitions.py`: tests T1-T9 of the code against the definitions and
    theorems (embedding and rho_nu scale, `d_B1_batch` = `eq:db_single`, Lemma lip_coord, the
    cap, `eq:upper_distortion` with and without the cap, the FPS metric, `eq:lebesgue` and
    admissibility, Theorem nu_rho on exact-d_B pairs, the certificate radii). Log in
    `results/test_paper2_definitions_2026-11-08.txt`: ALL PASS.

### Measured consequences (re-run 2026-11-09 to 2026-11-12; cap enforced, FPS in d_B, per-fold storage)

- **The certificate firing table is a plug-in diagnostic.** v1's "fires on 3 of 11 data sets"
  (NCI1 and DD at 100% of folds, NCI109 at 23%) was a property of the uniform-grid embedding
  with centroids and configuration from the same fold. On the FPS embedding with sample
  splitting (`cert_firing_valid_fps.py`, 5 seeds x 10 folds, 11 sets) the proof-valid radius
  certifies **0 of 11**, and so does the paper's own plug-in radius (iii): median
  radius/threshold is 13x-937x for the valid form, 2.5-2.8x for the trace plug-in on
  NCI1/DD/NCI109 (4.6-18x elsewhere) and 1.3-1.7x for its operator-norm variant on those
  three sets. The per-point valid certificate covers 0% everywhere. The plug-in correction is
  not of lower order: the prefactor R-bar/sqrt(tr Sigma_c) is 25-260 with the almost-sure
  R-bar (5.5-7.6 with the observed max norm).
- **Orbit5k headline.** The declared cell (triple_k15_top50, K = 200, alpha = 4.0) is
  **90.9 +/- 1.2** (3 seeds x 10 folds, sample s.d.), replacing 91.3 +/- 1.0 (one seed,
  population s.d.). The maximum over the 24-cell sweep is **91.2 +/- 1.3** (triple_k15_top100,
  K = 300, alpha = 4.0). Mean change over the sweep -0.12 pt; four cells >= 91.0 (were about
  ten). The 90.4 baseline reproduces as 90.44 +/- 0.87.
- **Graph table**, all ten sets on one method (PALACE FPS, K = 200, alpha = 0.75, cap),
  5 seeds x 10 folds, rho-Mah / nested-CV selector (v1 in parentheses): MUTAG 83.0 +/- 6.9 /
  86.4 +/- 7.8 (85.4 / 87.7); COX2 79.8 / 79.4 (81.0 / 79.1); DHFR 75.7 / 80.5 (75.1 / 80.2);
  PTC 60.2 / 57.0 (52.6 / 54.8); NCI1 71.4 / 70.8 (67.6 / 69.9); PROTEINS 71.4 / 70.6
  (grid 71.9); DD 75.8 / 75.9 (grid 75.7); IMDB-B 65.5 / 65.3 (grid 65.4); IMDB-M 43.2 / 43.5
  (grid 40.3); NCI109 71.3 / 70.3 (grid 67.1). The FPS embedding with the cap gains about
  4 points on NCI1/NCI109 and loses 2.4 on MUTAG; the rest is within fold noise.
- **alpha is immaterial under the cap** (`fps_radius_ablation`): COX2 78.2, DHFR 76.2, PTC 61.9
  at every alpha in [0.5, 3]; MUTAG 88.8 -> 88.5. With the cap most landmarks sit at
  r_k = d_B(p_k, Delta), so alpha only moves the few far-from-diagonal radii.
- **Audits qualitatively unchanged.** cor32 regularity: the worst-case hypothesis fails by
  10^3-10^4 (ratios rescaled to the proof's sigma^2 Delta^2 / 8 threshold), the variance-aware
  form holds on MUTAG and DHFR and fails on PTC and COX2. Non-interference strict form
  0-0.2%. Certificate-bound audit: rho_nu bound holds on 99.9-100% of qualifying pairs.
  Domain inflation identical to v1. nu-coherence 100% on all sets; Theorem nu_rho's minimum
  margin on MUTAG drops from 24x to 9x the floor. Measured stable rank per fold is 1.9
  (Orbit5k) to 7.6 (NCI109), not "<= 1.17".

### Known, left as is

- `CertifiedClassifier` in `embedding/nonuniform.py` (finding 14) is deprecated: it is not
  Algorithm 2, its radius is a plug-in diagnostic, and its former docstring claimed a
  correctness guarantee the theorems do not give. It now warns on construction; no paper
  script uses it.
- Seven secondary sweeps predate the cap and are footnoted as such in the paper
  (orbit_sweep, continuation, alpha_gamma, filtration_gamma, selection_statistics,
  complementarity, ksigma); the `.tex` tables under `results/paper_II/tables/` for
  complementarity, ksigma and selection_statistics are v1 outputs. *(Resolved in rc2.)*
- `results/paper_II/tables/fps_radius_ablation.csv` holds 100 rows per (dataset, alpha) cell
  (the 5 seeds x 10 folds appear twice); the table means are over all 100. *(Wrong: the
  second half was the pre-cap run; split in rc2.)*
- `recompute_cert_firing_quarter.py` (the v1 grid-embedding plug-in table) is shipped with the
  factor-2 fix but its inputs (`results/filtration_grid/*_records_newweights.csv`, the v1
  grid records) are not; see README.

### Reproducing v1 numbers

Every number reported before 2026-11-08 (arXiv v1 of PALACE, the preprint tables,
"91.3 +/- 1.0", "fires on 3 of 11", the v1 nu-coherence pair counts) was produced by the v1
code and reproduces **only** with it: check out the previous commit of this repository,
`922c9d7` (2026-07-12). The v2 code does not reproduce them even with `enforce_cap=False`,
because the FPS metric fix (item 2) changes every landmark selection and the certificate
scripts changed (items 7, 9, 10).
