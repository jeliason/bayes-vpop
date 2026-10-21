"""Run the fused worker with per-candidate error/timing receipts.

The upstream parquet collapses several errors into status 1. These receipts
retain the original messages so infrastructure errors are not treated as
numerical exclusions. No numerical or eligibility settings are changed.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from qsp_hpc.cpp import batch_runner
from qsp_hpc.batch.cpp_batch_worker import main

_original = batch_runner._run_one_fused_in_worker


def audited_worker(*args, **kwargs):
    started = time.monotonic()
    candidate = int(args[1])
    receipt = {'sample_index': candidate}
    try:
        result = _original(*args, **kwargs)
        receipt['scenarios'] = [
            {'name': row[0], 'status': row[1], 'error': row[7]}
            for row in result[3]
        ]
        return result
    except BaseException as exc:
        receipt['worker_exception'] = repr(exc)
        raise
    finally:
        receipt['seconds'] = time.monotonic() - started
        path = Path(os.environ['SBI_AUDIT_DIR']) / f'candidate-{candidate:06d}.json'
        path.write_text(json.dumps(receipt, indent=2) + '\n')


batch_runner._run_one_fused_in_worker = audited_worker


if __name__ == '__main__':
    config_path = Path(sys.argv[1]).resolve()
    root = config_path.parent
    manifest = json.loads((root / 'manifest.json').read_text())
    for name, expected in manifest['sha256'].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f'Input hash mismatch: {name}')
    config = json.loads(config_path.read_text())
    if int(config['max_workers']) != int(os.environ['SLURM_CPUS_PER_TASK']):
        raise SystemExit('Worker count differs from CPU allocation')
    index = int(os.environ['SLURM_ARRAY_TASK_ID'])
    for scenario in config['scenarios']:
        path = (Path(config['simulation_pool_path']) / scenario['simulation_pool_id']
                / scenario['batch_subdir'] / f'chunk_{index:03d}.parquet')
        if path.exists():
            raise SystemExit(f'Refusing to overwrite completed chunk: {path}')
    audit = Path(config['simulation_pool_path']).parent / 'audit' / f'chunk-{index:03d}'
    audit.mkdir(parents=True, exist_ok=False)
    os.environ['SBI_AUDIT_DIR'] = str(audit)
    main()
