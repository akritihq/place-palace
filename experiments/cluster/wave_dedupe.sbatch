#!/bin/bash
#SBATCH --job-name=p2-dedupe
#SBATCH --account=REDACTED_ACCOUNT
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=cluster/logs/wavededupe_%A_%a.out
#SBATCH --error=cluster/logs/wavededupe_%A_%a.err
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=REDACTED
#
# Measurement (2026-12-22): how far the graph table moves if class-aware FPS skips points another class
# already picked (fps_dedupe; A. D. Silberman's review on place-palace#2).  Writes only under
# results/filtration_grid/analysis/dedupe/; the stored tables are not touched.
#
#   0-9      count_landmark_twins, DS10 (as is and dedupe)
#   10-509   analyze_gamma_filt with PLEB_FPS_DEDUPE=1: ds = DS10[(i-10)//50], seed ((i-10)%50)//10, fold (i-10)%10
#   510-519  merge_seed_files + exp_outer_test_selected_filt on analysis/dedupe, DS10            (afterok 10-509)
#   520      compare_dedupe -> results/paper_II/dedupe_comparison.txt                             (afterok 0-9, 510-519)
#
#   A=$(sbatch --parsable --array=0-509 cluster/wave_dedupe.sbatch)
#   B=$(sbatch --parsable --array=510-519 --dependency=afterok:$A cluster/wave_dedupe.sbatch)
#   sbatch --array=520 --dependency=afterok:$B cluster/wave_dedupe.sbatch
#
set -euo pipefail
module purge; module load anaconda/2023.03
PYTHON="$HOME/.conda/envs/pleb-env/bin/python"; export PATH="$HOME/.conda/envs/pleb-env/bin:$PATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
cd "${PLEB_HOME:-$HOME/pleb6}"
mkdir -p cluster/logs results/filtration_grid/analysis/dedupe
TID=${SLURM_ARRAY_TASK_ID:-0}; W=${SLURM_CPUS_PER_TASK:-8}
echo "== p2-dedupe task $TID in $(pwd) @ $(git rev-parse --short HEAD) on $(hostname) $(date -Is) =="
"$PYTHON" -c "import sys; sys.path.insert(0,'.'); import utils.persistence as P; assert P.GRAPH_DIAGRAM_TAG == '1dd545a162', P.GRAPH_DIAGRAM_TAG_INPUTS"
A=results/filtration_grid/analysis; NEW=$A/dedupe
DS10=(MUTAG COX2 DHFR PTC NCI1 NCI109 PROTEINS DD IMDB-B IMDB-M)
CHEMOUT=(MUTAG COX2 DHFR PTC)

if [ "$TID" -le 9 ]; then
  "$PYTHON" -u experiments/count_landmark_twins.py --dataset "${DS10[$TID]}" --workers "$W"
elif [ "$TID" -le 509 ]; then
  I=$((TID - 10)); DS=${DS10[$((I / 50))]}; S=$(((I % 50) / 10)); F=$((I % 10))
  PLEB_FPS_DEDUPE=1 "$PYTHON" -u experiments/analyze_gamma_filt.py --dataset "$DS" --seeds "$S" --folds "$F" --workers "$W" \
      --out-dir "$NEW" --out-suffix "_with_mah_seed${S}_part${F}"
elif [ "$TID" -le 519 ]; then
  DS=${DS10[$((TID - 510))]}
  if [[ " ${CHEMOUT[*]} " == *" $DS "* ]]; then OUTS=(--out _full46_with_mah); else OUTS=(); fi
  "$PYTHON" experiments/merge_seed_files.py --dir "$NEW" ${OUTS[@]+"${OUTS[@]}"} "$DS"
  PLEB_FPS_DEDUPE=1 "$PYTHON" -u experiments/exp_outer_test_selected_filt.py --dataset "$DS" --workers "$W" --analysis-dir "$NEW" \
      | tee "$NEW/rerun_outer_test_${DS}.txt"
elif [ "$TID" -eq 520 ]; then
  "$PYTHON" experiments/compare_dedupe.py | tee results/paper_II/dedupe_comparison.txt
else
  echo "unknown task $TID"; exit 1
fi
echo "== done p2-dedupe task $TID @ $(date -Is) =="
