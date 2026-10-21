"""Create a small, verified Docker context from a benchmark source snapshot."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('payload', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.payload / 'manifest.json').read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    selected = {}
    for name, expected in manifest['sha256'].items():
        if name.split('/')[0] not in ('qspio-pdac', 'qsp-codegen', 'qsp-hpc-tools'):
            continue
        source = args.payload / name
        assert hashlib.sha256(source.read_bytes()).hexdigest() == expected, name
        target = args.output / 'sources' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        selected[name] = expected
    assert selected
    (args.output / 'source-manifest.json').write_text(json.dumps({
        'sources': manifest['sources'], 'sha256': selected}, indent=2) + '\n')
    here = Path(__file__).resolve().parent
    for name in ['Dockerfile', 'Apptainer.def', 'requirements.lock']:
        shutil.copy2(here / name, args.output / name)
    (args.output / 'pilot').mkdir()
    shutil.copy2(here / 'container_worker.py', args.output / 'pilot/container_worker.py')
    shutil.copy2(here / 'provision.sh', args.output / 'pilot/provision.sh')
    shutil.copy2(here.parent / 'delta_worker.py', args.output / 'pilot/delta_worker.py')
    print(f'Verified {len(selected)} source files; no patient data included: {args.output}')


if __name__ == '__main__':
    main()
