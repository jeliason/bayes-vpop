#!/bin/bash
# Stage an immutable snapshot, run fast tests, then the expensive synthetic suite.
set -euo pipefail
cd "$(dirname "$0")/.."
host=${VPOP_HOST:-hpc}
remote_parent=${VPOP_REMOTE_PARENT:-/scratch4/apopel1/jeliaso2/vpop/expanded-evidence-20260916-sampler-comparison}
remote_python=${VPOP_REMOTE_PYTHON:-$remote_parent/.venv/bin/python}
python=${VPOP_LOCAL_PYTHON:-.venv/bin/python}
config=${1:-validation/default.json}
# Remote strings are interpolated into SSH commands; accept only simple paths.
[[ "$host" =~ ^[a-zA-Z0-9_.-]+$ && "$remote_parent" =~ ^/[a-zA-Z0-9_./-]+$ && "$remote_python" =~ ^/[a-zA-Z0-9_./-]+$ ]] || exit 2
name="regression-$(date -u +%Y%m%dT%H%M%SZ)-$RANDOM"
local_run="output/$name"
remote_run="$remote_parent/$name"
count=$("$python" -m validation.run manifest --config "$config" --output "$local_run")
COPYFILE_DISABLE=1 tar --no-xattrs --exclude=__pycache__ --exclude=.DS_Store -czf "$local_run/snapshot.tar.gz" \
    src examples tests validation hpc pyproject.toml README.md Makefile -C "$local_run" manifest.json
ssh -o BatchMode=yes -o ConnectTimeout=15 "$host" "test -x '$remote_python' && mkdir '$remote_run'"
ssh -o BatchMode=yes -o ConnectTimeout=15 "$host" "tar xzf - -C '$remote_run'" < "$local_run/snapshot.tar.gz"
fast=$(ssh -o BatchMode=yes "$host" "cd '$remote_run' && sbatch --parsable --job-name=vpop-fast --account=apopel1 --partition=shared --ntasks=1 --cpus-per-task=8 --mem=8G --time=00:10:00 --output=fast-%j.log --wrap='$remote_python -m validation.run fast'")
array=$(ssh -o BatchMode=yes "$host" "cd '$remote_run' && sbatch --parsable --dependency=afterok:$fast --array=0-$((count-1))%8 --export=ALL,VPOP_PYTHON='$remote_python' hpc/regression-task.sbatch")
summary=$(ssh -o BatchMode=yes "$host" "cd '$remote_run' && sbatch --parsable --job-name=vpop-report --account=apopel1 --partition=shared --ntasks=1 --cpus-per-task=2 --mem=4G --time=00:05:00 --dependency=afterany:$array --output=summary-%j.log --wrap='PYTHONPATH=.:src:examples $remote_python -m validation.run summarize'")
printf 'host=%s\nremote_directory=%s\nfast_job=%s\narray_job=%s\nreport_job=%s\n' \
    "$host" "$remote_run" "$fast" "$array" "$summary" | tee "$local_run/submission.txt"
printf 'Local manifest and snapshot: %s\n' "$local_run"
