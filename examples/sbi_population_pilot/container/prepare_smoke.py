"""Make a fresh eight-candidate config to exercise the container entry point."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.run / 'manifest.json').read_text())
    sources = ('qspio-pdac', 'qsp-codegen', 'qsp-hpc-tools')
    for name, expected in manifest['sha256'].items():
        if name.split('/')[0] in sources:
            continue
        source = args.run / name
        assert hashlib.sha256(source.read_bytes()).hexdigest() == expected, name
        dest = args.output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    config = json.loads((args.output / 'worker.json').read_text())
    config.update(n_simulations=8, jobs_per_chunk=8, max_workers=4,
                  param_csv=str(args.output / 'inputs/theta.csv'),
                  simulation_pool_path=str(args.results.resolve() / 'pools'),
                  evolve_cache_root=str(args.results.resolve() / 'evolve-cache'))
    path = args.output / 'worker.json'
    path.write_text(json.dumps(config, indent=2) + '\n')
    manifest['sha256']['worker.json'] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
