#!/bin/bash
#SBATCH --job-name=vpop-bank-sensitivity
#SBATCH --account=apopel1
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-5
#SBATCH --output=bank-%A_%a.log

set -euo pipefail
# Submit from the existing staged mixed-evidence comparison directory.
export PYTHONPATH="$PWD/code:$PWD/code/src:$PWD/code/examples"
export OMP_NUM_THREADS=8
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=true
export PYTHONUNBUFFERED=1
sizes=(2048 2048 8192 8192 32768 32768)
banks=(base independent base independent base independent)
size=${sizes[$SLURM_ARRAY_TASK_ID]}
bank=${banks[$SLURM_ARRAY_TASK_ID]}
.venv/bin/python code/examples/mixed_evidence.py \
    --paper-root paper --output "validation-results/bank_${size}_${bank}" \
    --compare-samplers --comparison-bank "$bank" --comparison-sampler nuts \
    --observations observations.npz --patients "$size" \
    --warmup 500 --samples 1500 --nuts-chains 4
