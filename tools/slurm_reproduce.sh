#!/bin/bash
# Reproduce a committed sweep on a Slurm cluster. Generalises scripts/slurm_phase0.sh, which
# only covers Phase 0.
#
#   sbatch tools/slurm_reproduce.sh 0        # Phase 0  (GPU: reinvent + augmented_memory)
#   sbatch tools/slurm_reproduce.sh 1        # Phase 1  (GPU)
#   sbatch tools/slurm_reproduce.sh 2        # Phase 2  (GPU)
#   sbatch tools/slurm_reproduce.sh 3        # Phase 3  (CPU only -- and see the note below)
#
# WHAT REPRODUCTION MEANS HERE. Every phase ran 12 concurrent optimizations in one interpreter,
# and set_all_seeds sets PROCESS-GLOBAL RNGs, so concurrent runs draw from each other's stream.
# A re-run reproduces the DISTRIBUTION, not the manifest. Individual cells will not match their
# recorded values. No verdict depends on a single run. See the two ADDENDUM-2026-11-22 files.
#
# PHASE 3 WILL REFUSE TO START. run_sweep_phase3.py checks the pre-registration and exits while
# delta_p and seeds are null. That is the designed safety: Stage A returned UNRESOLVABLE
# (delta_P=0.019 below the 0.14 floor), so there is no frozen rule to run against. Do not route
# around it.
#
#SBATCH --job-name=lce-repro
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/lce_repro_%j.out

set -euo pipefail
PHASE="${1:?usage: sbatch tools/slurm_reproduce.sh <0|1|2|3>}"

case "$PHASE" in
  0) RUNNER=scripts/run_sweep.py ;;
  1) RUNNER=scripts/run_sweep_phase1.py ;;
  2) RUNNER=scripts/run_sweep_phase2.py ;;
  3) RUNNER=scripts/run_sweep_phase3.py ;;
  *) echo "unknown phase: $PHASE" >&2; exit 2 ;;
esac

# VRAM is not the constraint: the only thing on the GPU is a 4.18 M-parameter SMILES RNN, about
# 1.0-1.5 GB per run, ~4.4 GB observed at 12 workers. Throughput is set by CORE COUNT, because
# every PMO oracle and all of graph_ga are CPU-bound. Phase 3 needs no GPU at all.
module load cuda/12.6 2>/dev/null || module load cuda/11.8 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lce

cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs

# Fail loudly if the dangerous pin slipped, BEFORE spending the allocation.
python - <<'PY'
import sklearn, numpy, sys
if sklearn.__version__ != "1.2.2":
    sys.exit(f"REFUSING: scikit-learn is {sklearn.__version__}, must be 1.2.2 "
             "(>=1.3 silently returns 0.0 from TDC drd2/jnk3)")
print(f"pins ok: scikit-learn {sklearn.__version__}, numpy {numpy.__version__}")
PY

echo "phase $PHASE via $RUNNER, ${SLURM_CPUS_PER_TASK:-8} workers"
python "$RUNNER" --workers "${SLURM_CPUS_PER_TASK:-8}"
