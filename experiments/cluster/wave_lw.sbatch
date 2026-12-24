#!/bin/bash
#SBATCH --job-name=p2-lw
#SBATCH --account=REDACTED_ACCOUNT
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=cluster/logs/wavelw_%A_%a.out
#SBATCH --error=cluster/logs/wavelw_%A_%a.err
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=REDACTED
#
# rho_Mah with the Ledoit-Wolf covariance of def:kernel_mah (2026-12-21); the tables used a fixed ridge.
# Only that column is recomputed.  Needs the diagram caches of wave_graph.sbatch (tag 1dd545a162) under data/.
#
#   0-49     recompute, graph tables: ds = DS10[i//5], seed i%5
#   50-139   recompute, (K, sigma) grid: MUTAG (ksigma_union) 50-94, PTC (ksigma_capfix) 95-139
#   140      apply: write the columns back (refuses if any row is missing)                 (afterok 0-139)
#   141-150  exp_outer_test_selected_filt, DS10                                             (afterok 140)
#   151      tab_selection_statistics_postcap, tab_ksigma_capfix                            (afterok 140)
#
#   A=$(sbatch --parsable --array=0-139 cluster/wave_lw.sbatch)
#   B=$(sbatch --parsable --array=140 --dependency=afterok:$A cluster/wave_lw.sbatch)
#   sbatch --array=141-151 --dependency=afterok:$B cluster/wave_lw.sbatch
#
set -euo pipefail
module purge; module load anaconda/2023.03
PYTHON="$HOME/.conda/envs/pleb-env/bin/python"; export PATH="$HOME/.conda/envs/pleb-env/bin:$PATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
cd "${PLEB_HOME:-$HOME/pleb5}"
mkdir -p cluster/logs
TID=${SLURM_ARRAY_TASK_ID:-0}; W=${SLURM_CPUS_PER_TASK:-8}
echo "== p2-lw task $TID in $(pwd) @ $(git rev-parse --short HEAD) on $(hostname) $(date -Is) =="
"$PYTHON" -c "import sys; sys.path.insert(0,'.'); import utils.persistence as P; assert P.GRAPH_DIAGRAM_TAG == '1dd545a162', P.GRAPH_DIAGRAM_TAG_INPUTS"
A=results/filtration_grid/analysis
DS10=(MUTAG COX2 DHFR PTC NCI1 NCI109 PROTEINS DD IMDB-B IMDB-M)
CSV10=(mutag_full46 cox2_full46 dhfr_full46 ptc_full46 nci1 nci109 proteins dd imdb-b imdb-m)
KG=(100 200 500); SG=(1e-4 1e-3 1e-2)

if [ "$TID" -le 49 ]; then
  D=$((TID / 5))
  "$PYTHON" -u experiments/recompute_rho_mah.py run --dataset "${DS10[$D]}" --seed $((TID % 5)) --workers "$W" \
      --csv "$A/gamma_filt_${CSV10[$D]}_with_mah.csv"
elif [ "$TID" -le 139 ]; then
  I=$((TID - 50)); J=$((I % 45)); K=${KG[$((J / 15))]}; SIG=${SG[$(((J % 15) / 5))]}; S=$((J % 5))
  if [ "$I" -lt 45 ]; then DS=MUTAG; DIR=ksigma_union; else DS=PTC; DIR=ksigma_capfix; fi
  "$PYTHON" -u experiments/recompute_rho_mah.py run --dataset "$DS" --K "$K" --sigma "$SIG" --workers "$W" \
      --csv "$A/$DIR/gamma_filt_${DS,,}_K${K}_sig${SIG}_seed${S}.csv"
elif [ "$TID" -eq 140 ]; then
  [ "$(ls $A/mah_lw/*.csv | wc -l)" -eq 140 ] || { echo "expected 140 files in $A/mah_lw"; exit 1; }
  "$PYTHON" -u experiments/recompute_rho_mah.py apply
elif [ "$TID" -le 150 ]; then
  DS=${DS10[$((TID - 141))]}
  "$PYTHON" -u experiments/exp_outer_test_selected_filt.py --dataset "$DS" --workers "$W" | tee "results/rerun_outer_test_${DS}.txt"
elif [ "$TID" -eq 151 ]; then
  "$PYTHON" experiments/tab_selection_statistics_postcap.py
  "$PYTHON" experiments/tab_ksigma_capfix.py
else
  echo "unknown task $TID"; exit 1
fi
echo "== done p2-lw task $TID @ $(date -Is) =="
