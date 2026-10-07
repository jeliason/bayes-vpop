#!/bin/bash
#SBATCH --job-name=vpop-validation
#SBATCH --account=apopel1
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-5
#SBATCH --output=validation-%A_%a.log

set -euo pipefail
export PYTHONPATH="$PWD/validation-code:$PWD/validation-code/src:$PWD/validation-code/examples"
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=true
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
.venv/bin/python -m unittest discover -s validation-code/tests
task=$SLURM_ARRAY_TASK_ID
if ((task < 4)); then
    .venv/bin/python validation-code/examples/validate_population.py recovery \
        --replicate "$task" --output "validation-results/recovery_${task}"
elif ((task == 4)); then
    .venv/bin/python validation-code/examples/validate_population.py stress \
        --output validation-results/ipd_stress
else
    .venv/bin/python validation-code/examples/validate_population.py counts \
        --output validation-results/multinomial_recovery
fi
