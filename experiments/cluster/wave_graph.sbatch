#!/bin/bash
#SBATCH --job-name=p2-graph
#SBATCH --account=REDACTED_ACCOUNT
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=cluster/logs/wavegraph_%A_%a.out
#SBATCH --error=cluster/logs/wavegraph_%A_%a.err
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=REDACTED
#
# Paper II graph re-run after the cache-key fix (2026-12-14, notes/graph-cache-collision-2026-12-14.md):
# extended and union-H0 diagrams shared one cache file, so the 2026-11 graph tables and audits read a mix.
# The pipeline's mode is union-H0 (the paper's text is being aligned). Cache files are now tagged
# (utils.persistence.GRAPH_DIAGRAM_TAG), so nothing old is read. PLEB_HOME=$HOME/pleb5 (fresh clone);
# data/ -> ~/pleb/data (raw TU sets; the tagged caches are new files there).
# --time / --mem / --dependency are set at submission per range.
#
#   0-239    build_graph_caches: ds = DS10[i//24], atomic filtration i%24 (index past the pool: no-op)
#   240-739  analyze_gamma_filt: ds = DS10[(i-240)//50], seed ((i-240)%50)//10, fold (i-240)%10     (afterok 0-239)
#   740-829  analyze_gamma_filt K/sigma grid, MUTAG|PTC x K 100 200 500 x sigma 1e-4 1e-3 1e-2 x seed 0-4 (afterok 0-239)
#   830-839  cert_firing_valid_fps, DS10                                                               (afterok 0-239)
#   840-845  audits: cor32, fps_radius_ablation, noninterference, certificate_bound, nu_coherence, tda_gnn baseline (afterok 0-239)
#   846-855  merge_seed_files + exp_outer_test_selected_filt, DS10                                     (afterok 240-739)
#   856      exp_pv_joint_feature (added 2026-12-24)
# Since 2026-12-24 class-aware FPS deduplicates landmarks by default (embedding/nonuniform.py, fps_dedupe);
# the K/sigma grid then writes to analysis/ksigma_dedupe (KSIGMA_DIR to override).
#
set -euo pipefail
module purge; module load anaconda/2023.03
PYTHON="$HOME/.conda/envs/pleb-env/bin/python"; export PATH="$HOME/.conda/envs/pleb-env/bin:$PATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
cd "${PLEB_HOME:-$HOME/pleb5}"
KSDIR=${KSIGMA_DIR:-ksigma_dedupe}   # ksigma_union: the 2026-12-14 run (before fps_dedupe)
mkdir -p cluster/logs results/filtration_grid/analysis/$KSDIR results/paper_II/tables
TID=${SLURM_ARRAY_TASK_ID:-0}
echo "== p2-graph task $TID in $(pwd) @ $(git rev-parse --short HEAD) on $(hostname) $(date -Is) =="
"$PYTHON" -c "import sys; sys.path.insert(0,'.'); import utils.persistence as P; print('diagram tag', P.GRAPH_DIAGRAM_TAG, P.GRAPH_DIAGRAM_TAG_INPUTS)"
DS10=(MUTAG COX2 DHFR PTC NCI1 NCI109 PROTEINS DD IMDB-B IMDB-M)
CHEMOUT=(MUTAG COX2 DHFR PTC)          # merged as _full46_with_mah (NCI1 as _with_mah; the social sets default)
AUDITS=(audit_cor32_regularity exp_fps_radius_ablation_pii exp_noninterference_audit exp_certificate_bound_audit audit_nu_coherence_pii exp_tda_gnn_baseline_pii exp_pv_joint_feature)
KG=(100 200 500); SG=(1e-4 1e-3 1e-2); DS2=(MUTAG PTC)
W=${SLURM_CPUS_PER_TASK:-8}

if [ "$TID" -le 239 ]; then
  "$PYTHON" -u experiments/build_graph_caches.py --dataset "${DS10[$((TID / 24))]}" --index $((TID % 24))
elif [ "$TID" -le 739 ]; then
  I=$((TID - 240)); DS=${DS10[$((I / 50))]}; S=$(((I % 50) / 10)); F=$((I % 10))
  "$PYTHON" -u experiments/analyze_gamma_filt.py --dataset "$DS" --seeds "$S" --folds "$F" --workers "$W" \
      --out-suffix "_with_mah_seed${S}_part${F}"
elif [ "$TID" -le 829 ]; then
  I=$((TID - 740)); DS=${DS2[$((I / 45))]}; J=$((I % 45)); K=${KG[$((J / 15))]}; SIG=${SG[$(((J % 15) / 5))]}; S=$((J % 5))
  "$PYTHON" -u experiments/analyze_gamma_filt.py --dataset "$DS" --seeds "$S" --workers "$W" --K "$K" --sigma "$SIG" \
      --out-dir results/filtration_grid/analysis/$KSDIR --out-suffix "_K${K}_sig${SIG}_seed${S}"
elif [ "$TID" -le 839 ]; then
  D=${DS10[$((TID - 830))]}
  "$PYTHON" -u experiments/cert_firing_valid_fps.py --dataset "$D" | tee "results/paper_II/cert_firing_valid_fps_$D.txt"
elif [ "$TID" -le 845 ] || [ "$TID" -eq 856 ]; then
  if [ "$TID" -eq 856 ]; then SCRIPT=${AUDITS[6]}; else SCRIPT=${AUDITS[$((TID - 840))]}; fi
  "$PYTHON" -u "experiments/$SCRIPT.py" | tee "results/rerun_${SCRIPT}.txt"
elif [ "$TID" -le 855 ]; then
  DS=${DS10[$((TID - 846))]}
  if [[ " ${CHEMOUT[*]} " == *" $DS "* ]]; then OUTS=(--out _full46_with_mah); elif [ "$DS" = NCI1 ]; then OUTS=(--out _with_mah); else OUTS=(); fi
  "$PYTHON" experiments/merge_seed_files.py ${OUTS[@]+"${OUTS[@]}"} "$DS"
  "$PYTHON" -u experiments/exp_outer_test_selected_filt.py --dataset "$DS" --workers "$W" | tee "results/rerun_outer_test_${DS}.txt"
else
  echo "unknown task $TID"; exit 1
fi
echo "== done p2-graph task $TID @ $(date -Is) =="
