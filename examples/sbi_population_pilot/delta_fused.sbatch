#!/bin/bash
# Draft Delta worker wrapper. Submit with --account=<confirmed CPU account>
# and --array=<confirmed chunk range>%<concurrency cap>. No jobs auto-submit.
#SBATCH --job-name=sbi_fused_pilot
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=sbi-fused-%A_%a.out
#SBATCH --error=sbi-fused-%A_%a.err
set -euo pipefail

: "${QSP_PYTHON:?Set QSP_PYTHON to the verified Delta environment Python}"
: "${SLURM_ARRAY_TASK_ID:?Submit as an array job}"
config_path="${1:?Pass an absolute fused worker configuration path}"
test -f "$config_path"
if [[ -n "${QSP_RUNTIME_MODULES:-}" ]]; then
    read -r -a runtime_modules <<< "$QSP_RUNTIME_MODULES"
    module load "${runtime_modules[@]}"
fi
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
"$QSP_PYTHON" - "$config_path" <<'PY'
import json, os, sys
config = json.load(open(sys.argv[1]))
if not config.get('scenarios'):
    raise SystemExit('Expected a fused multi-scenario configuration')
# The pinned worker config must also set its parallelism to the allocation.
print('Allocated CPUs:', os.environ.get('SLURM_CPUS_PER_TASK'))
PY
exec "$QSP_PYTHON" "$(dirname "$config_path")/delta_worker.py" "$config_path"
