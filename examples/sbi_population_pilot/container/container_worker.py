"""Execute an unchanged host worker config with the image's pinned simulator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def image_sources():
    manifest = json.loads(Path('/opt/source-manifest.json').read_text())
    for name, expected in manifest['sha256'].items():
        if digest(Path('/opt/src') / name) != expected:
            raise ValueError(f'Image source mismatch: {name}')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', nargs='?', type=Path)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--verify-sources', action='store_true')
    args = parser.parse_args()
    image = image_sources()
    if args.verify_sources:
        return
    import delta_worker  # install the original per-patient error receipt wrapper
    from qsp_hpc.batch.cpp_batch_worker import run_fused_chunk
    from qsp_hpc.utils.logging_config import setup_logger
    setup_logger('qsp_hpc', level='INFO')
    if args.check:
        subprocess.run(['sha256sum', '--check', '/opt/binary.sha256'], check=True)
        # The driver's --help exit code is 1; ensure it actually emits usage.
        result = subprocess.run(['/opt/src/qspio-pdac/cpp/sim/build/qsp_sim', '--help'], capture_output=True)
        assert result.returncode in (0, 1) and b'Usage:' in result.stdout + result.stderr
        print('Image sources, binary, and Python worker imports verified')
        return
    if args.config is None:
        parser.error('Pass the mounted worker.json, or --check')
    root = args.config.resolve().parent
    run = json.loads((root / 'manifest.json').read_text())
    for name, expected in run['sha256'].items():
        if name in image['sha256']:
            if image['sha256'][name] != expected:
                raise ValueError(f'Run/image source mismatch: {name}')
        elif digest(root / name) != expected:
            raise ValueError(f'Run input mismatch: {name}')
    if not set(image['sha256']).issubset(run['sha256']):
        raise ValueError('Run manifest does not identify all image sources')
    config = json.loads(args.config.read_text())
    model_prefix = run['remote_root'] + '/qspio-pdac'
    config = json.loads(json.dumps(config).replace(model_prefix, '/opt/src/qspio-pdac'))
    index = int(os.environ['SLURM_ARRAY_TASK_ID'])
    assert config['max_workers'] == int(os.environ['SLURM_CPUS_PER_TASK'])
    for scenario in config['scenarios']:
        output = (Path(config['simulation_pool_path']) / scenario['simulation_pool_id'] /
                  scenario['batch_subdir'] / f'chunk_{index:03d}.parquet')
        if output.exists():
            raise FileExistsError(output)
    audit = Path(config['simulation_pool_path']).parent / 'audit' / f'chunk-{index:03d}'
    audit.mkdir(parents=True, exist_ok=False)
    os.environ['SBI_AUDIT_DIR'] = str(audit)
    run_fused_chunk(config, index)


if __name__ == '__main__':
    main()
