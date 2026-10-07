#!/bin/bash
#SBATCH --job-name=vpop-regression
#SBATCH --account=apopel1
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=task-%A_%a.log
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/src:$PWD/examples"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
"${VPOP_PYTHON:?Set the staged Python environment}" -m validation.run task --index "$SLURM_ARRAY_TASK_ID"
