#!/bin/bash
# Arguments: absolute build context, absolute output image path.
# Submit with --account=<confirmed CPU account>.
#SBATCH --job-name=sbi_container_build
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=container-build-%j.log
set -euo pipefail
context="${1:?Pass context directory}"
image="${2:?Pass output SIF path}"
test ! -e "$image"
export APPTAINER_CACHEDIR="$(dirname "$image")/apptainer-cache"
# Build on node-local disk to avoid installing thousands of files on Lustre.
export APPTAINER_TMPDIR
APPTAINER_TMPDIR=$(mktemp -d "${TMPDIR:-/tmp}/sbi-container-${SLURM_JOB_ID}.XXXXXX")
trap 'rm -rf "$APPTAINER_TMPDIR"' EXIT
mkdir -p "$APPTAINER_CACHEDIR"
cd "$context"
apptainer build --fakeroot "$image" Apptainer.def
apptainer exec --cleanenv "$image" /opt/venv/bin/python /opt/pilot/container_worker.py --check
sha256sum "$image" > "$image.sha256"
