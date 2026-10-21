"""Package pinned local sources and a fixed reference-population candidate pool.

Only prepares files; never submits jobs. Candidate IDs are stable across retries.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

import numpy as np
import pandas as pd
from scipy.special import expit
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--projects', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--remote', required=True)
    ap.add_argument('--scratch', required=True)
    args = ap.parse_args()
    out = args.output.resolve()
    stage = out / 'payload'
    stage.mkdir(parents=True, exist_ok=False)
    manifest = {'sources': {}, 'sha256': {}}
    selections = {
        'qspio-pdac': ['cpp/sim', 'cpp/qsp/ode', 'resources/cpp', 'scenarios'],
        'qsp-codegen': ['cpp', 'src/qsp_codegen', 'pyproject.toml', 'README.md', 'LICENSE'],
        'qsp-hpc-tools': ['qsp_hpc', 'pyproject.toml', 'README.md', 'LICENSE'],
    }
    for repo, prefixes in selections.items():
        root = args.projects / repo
        files = subprocess.check_output(['git', 'ls-files', '-z'], cwd=root).decode().split('\0')
        manifest['sources'][repo] = {
            'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root).decode().strip(),
            'status': subprocess.check_output(['git', 'status', '--short'], cwd=root).decode(),
            'snapshot': 'Working-tree contents of selected tracked files; hashes authoritative',
        }
        for name in files:
            if not name or not any(name == p or name.startswith(p + '/') for p in prefixes):
                continue
            src, dst = root / name, stage / repo / name
            if src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
    calibration = args.projects / 'pdac-vpop-calibration'
    for name in ['prior.npz', 'expanded_reduction_basis.npz']:
        (stage / 'inputs').mkdir(exist_ok=True)
        shutil.copy2(calibration / 'artifacts' / name, stage / 'inputs' / name)
    prior = np.load(stage / 'inputs/prior.npz')
    names = prior['names'].tolist()
    # c_mu = c_w = 0: exactly the reference population used in the direct pilot.
    rng = np.random.default_rng(20261021)
    z = rng.normal(size=(1024, len(names)))
    latent = prior['mu_0'] + prior['omega_0'] * (z @ prior['L_R'].T)
    bounded = prior['logit'].astype(bool)
    values = np.empty_like(latent)
    values[:, bounded] = expit(latent[:, bounded])
    values[:, ~bounded] = np.exp(latent[:, ~bounded])
    assert np.isfinite(values).all()
    frame = pd.DataFrame(values, columns=names)
    frame.insert(0, 'sample_index', np.arange(1024))
    frame.to_csv(stage / 'inputs/theta.csv', index=False)
    pd.DataFrame({'sample_index': np.arange(1024), 'population_id': 'reference',
                  'seed': 20261021}).to_csv(stage / 'inputs/candidate_design.csv', index=False)
    root = args.remote
    model = root + '/qspio-pdac'
    scenarios = []
    for name in ['baseline_no_treatment', 'clinical_progression',
                 'gvax_neoadjuvant', 'gvax_nivo_neoadjuvant']:
        filename = name + ('_zheng2022' if name.startswith('gvax') else '') + '.yaml'
        spec = yaml.safe_load((stage / 'qspio-pdac/scenarios' / filename).read_text())
        if name == 'clinical_progression':
            assert spec['sim_config']['stop_time'] >= 90
        scenarios.append({'name': name, 'simulation_pool_id': name,
                          'batch_subdir': 'benchmark', 'samples_start_offset': 0,
                          'scenario_yaml': model + '/scenarios/' + filename,
                          'drug_metadata_yaml': model + '/resources/cpp/drug_metadata.yaml'})
    healthy = yaml.safe_load((stage / 'qspio-pdac/resources/cpp/healthy_state.yaml').read_text())
    assert not healthy.get('evolve', {}).get('diagnostic_bounds', False)
    config = {'binary_path': model + '/cpp/sim/build/qsp_sim',
              'template_path': model + '/resources/cpp/param_all.xml',
              'param_csv': root + '/inputs/theta.csv', 'n_simulations': 1024,
              'jobs_per_chunk': 512, 'max_workers': 8, 'seed': 20261021,
              't_end_days': 365, 'min_cadence_hours': 12, 'per_sim_timeout_s': 15,
              'healthy_state_yaml': model + '/resources/cpp/healthy_state.yaml',
              'evolve_cache_root': args.scratch + '/evolve-cache',
              'simulation_pool_path': args.scratch + '/pools', 'scenarios': scenarios}
    (stage / 'worker.json').write_text(json.dumps(config, indent=2) + '\n')
    shutil.copy2(Path(__file__).with_name('delta_fused.sbatch'), stage / 'delta_fused.sbatch')
    shutil.copy2(Path(__file__).with_name('delta_worker.py'), stage / 'delta_worker.py')
    manifest.update(candidate_count=1024, population='reference', seed=20261021,
                    independent_recovery_target=False, remote_root=root,
                    scratch_root=args.scratch, coordinates=[0.] * 156)
    for path in sorted(stage.rglob('*')):
        if path.is_file():
            manifest['sha256'][str(path.relative_to(stage))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    with tarfile.open(out / 'payload.tar.gz', 'w:gz') as archive:
        for path in sorted(stage.iterdir()):
            archive.add(path, arcname=path.name)
    print(json.dumps({'archive': str(out / 'payload.tar.gz'),
                      'files': len(manifest['sha256']), 'candidates': 1024}))


if __name__ == '__main__':
    main()
