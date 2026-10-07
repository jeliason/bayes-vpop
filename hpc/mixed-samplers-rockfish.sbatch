#!/bin/bash
#SBATCH --job-name=vpop-mixed-samplers
#SBATCH --account=apopel1
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#SBATCH --output=slurm-%A_%a.log

set -euo pipefail
# Submit from a staged directory containing code/, paper/, and observations.npz.
export PYTHONPATH="$PWD/code:$PWD/code/src:$PWD/code/examples"
export OMP_NUM_THREADS=8
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=true
export PYTHONUNBUFFERED=1
lscpu
.venv/bin/python - <<'PY'
import jax
from sampler_checks import check_aies_complementary_update
print('Devices:', jax.devices(), flush=True)
assert all(device.platform == 'cpu' for device in jax.devices())
check_aies_complementary_update()
PY
.venv/bin/python -m unittest discover -s code/tests
banks=(base base independent independent)
samplers=(nuts aies nuts aies)
bank=${banks[$SLURM_ARRAY_TASK_ID]}
sampler=${samplers[$SLURM_ARRAY_TASK_ID]}
mkdir -p array-results
.venv/bin/python -m pip freeze > "array-results/${bank}_${sampler}-environment.txt"
.venv/bin/python code/examples/mixed_evidence.py \
    --paper-root paper --output "array-results/${bank}_${sampler}" --compare-samplers \
    --comparison-bank "$bank" --comparison-sampler "$sampler" \
    --observations observations.npz --patients 8192 \
    --warmup 300 --samples 500 --nuts-chains 2 --ensembles 2
