#!/bin/bash
#SBATCH --job-name=p2-jmlr
#SBATCH --account=REDACTED_ACCOUNT
#SBATCH --partition=cpu
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --output=cluster/logs/wavejmlr_%A_%a.out
#SBATCH --error=cluster/logs/wavejmlr_%A_%a.err
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=REDACTED
#
# Paper II, JMLR version (2026-12-11): every Orbit5k table after the clearance-cap fix in the
# scripts' radius rebuild, and the remaining pre-cap secondary tables.  PLEB_HOME=$HOME/pleb3
# (fresh clone; ~/pleb2 keeps the November outputs).  --time is overridden at submission per range.
#
#   0-71    push92: seed = 42 + i//24, config = i%24 (configs 8-19 are top-100: submit with 4 h)
#   72      exp_reproduce_orbit5k_90                     (tab:palace_headline)
#   73      exp_orbit5k_filt_sweep                       (tab:filtration_gamma)
#   74      exp_palace_gamma_consolidate                 (tab:alpha_gamma, K axis)
#   75      exp_palace_gamma_sigma                       (sigma axis)
#   76      exp_palace_kernel_comparison                 (par:kernel_comparison)
#   77-81   exp_orbit5k_ksweep_capped K in 50 100 200 500 800   (tab:orbit_sweep)
#   82-171  analyze_gamma_filt K/sigma grid: ds = MUTAG|PTC, K in 100 200 500, sigma in 1e-4 1e-3 1e-2,
#           seed 0-4 (all folds)                     (tab:ksigma_sensitivity)
#   172-183 exp_orbit5k_same_classifier: method = palace|pi|pi_wide|landscape (i-172)//3, seed 42+(i-172)%3
#           (same-classifier baseline comparison; submitted from ~/pleb4, 4 h)
#
set -euo pipefail
module purge; module load anaconda/2023.03
PYTHON="$HOME/.conda/envs/pleb-env/bin/python"; export PATH="$HOME/.conda/envs/pleb-env/bin:$PATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "${PLEB_HOME:-$HOME/pleb3}"
mkdir -p cluster/logs results/orbit5k_final_sweep results/filtration_grid/analysis/ksigma_capfix
TID=${SLURM_ARRAY_TASK_ID:-0}
echo "== p2-jmlr task $TID in $(pwd) @ $(git rev-parse --short HEAD) on $(hostname) $(date -Is) =="
W=${SLURM_CPUS_PER_TASK:-10}
KS=(50 100 200 500 800); KG=(100 200 500); SG=(1e-4 1e-3 1e-2); DS2=(MUTAG PTC)

if [ "$TID" -le 71 ]; then
  S=$((42 + TID / 24)); CFG=$((TID % 24))
  PUSH92_SEEDS=$S PUSH92_CONFIGS=$CFG PUSH92_OUT_SUFFIX="_capfix_seed${S}_cfg${CFG}" "$PYTHON" -u experiments/exp_orbit5k_push92.py
elif [ "$TID" -eq 72 ]; then
  "$PYTHON" -u experiments/exp_reproduce_orbit5k_90.py | tee results/orbit5k_reproduce_90_capfix.txt
elif [ "$TID" -eq 73 ]; then
  "$PYTHON" -u experiments/exp_orbit5k_filt_sweep.py | tee results/orbit5k_filt_sweep_capfix.txt
elif [ "$TID" -eq 74 ]; then
  "$PYTHON" -u experiments/exp_palace_gamma_consolidate.py | tee results/orbit5k_gamma_consolidate_capfix.txt
elif [ "$TID" -eq 75 ]; then
  "$PYTHON" -u experiments/exp_palace_gamma_sigma.py | tee results/orbit5k_gamma_sigma_capfix.txt
elif [ "$TID" -eq 76 ]; then
  "$PYTHON" -u experiments/exp_palace_kernel_comparison.py | tee results/orbit5k_kernel_comparison_capfix.txt
elif [ "$TID" -le 81 ]; then
  ORBIT_KSWEEP_K=${KS[$((TID - 77))]} "$PYTHON" -u experiments/exp_orbit5k_ksweep_capped.py
elif [ "$TID" -ge 172 ] && [ "$TID" -le 183 ]; then
  M=(palace pi pi_wide landscape); I=$((TID - 172))
  SAME_METHOD=${M[$((I / 3))]} SAME_SEED=$((42 + I % 3)) "$PYTHON" -u experiments/exp_orbit5k_same_classifier.py
elif [ "$TID" -le 171 ]; then
  I=$((TID - 82)); DS=${DS2[$((I / 45))]}; J=$((I % 45)); K=${KG[$((J / 15))]}; SIG=${SG[$(((J % 15) / 5))]}; S=$((J % 5))
  "$PYTHON" -u experiments/analyze_gamma_filt.py --dataset "$DS" --seeds "$S" --workers "$W" --K "$K" --sigma "$SIG" \
      --out-dir results/filtration_grid/analysis/ksigma_capfix --out-suffix "_K${K}_sig${SIG}_seed${S}"
fi
echo "== done $(date -Is) =="
