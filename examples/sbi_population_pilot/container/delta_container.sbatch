#!/bin/bash
# Submit with --account=<CPU account> --array=<chunks>%<concurrency>.
# Arguments: image.sif absolute-worker.json absolute-output-root
# Use a fresh output root/config; never overwrite native benchmark outputs.
#SBATCH --job-name=sbi_fused_container
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=sbi-container-%A_%a.out
#SBATCH --error=sbi-container-%A_%a.err
set -euo pipefail
image="${1:?Pass absolute SIF path}"
config="${2:?Pass absolute worker config path}"
output="${3:?Pass absolute output root}"
: "${SLURM_ARRAY_TASK_ID:?Submit as an array}"
test -f "$image"
test -f "$config"
test -d "$output"
# Preserve absolute paths in the original config while keeping input read-only.
exec apptainer exec --cleanenv \
    --bind "$(dirname "$config"):$(dirname "$config"):ro" \
    --bind "$output:$output:rw" \
    --env "SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID" \
    --env "SLURM_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK" \
    "$image" /opt/venv/bin/python /opt/pilot/container_worker.py "$config"
