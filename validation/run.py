"""Single entry point for fast tests and the staged synthetic validation suite."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def tasks(config):
    return ([dict(kind='calibration', replicate=i) for i in range(config['calibration_replicates'])]
            + [dict(kind='stress', dimension=d) for d in config['stress_dimensions']]
            + [dict(kind='grouped_counts', mode=m) for m in config.get('grouped_counts', {}).get('modes', [])])


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_config(path):
    config = json.loads(path.read_text())
    if config['schema_version'] != 1:
        raise ValueError('Unsupported validation schema')
    if config['chains'] < 4 or config['samples'] < 100 or config['warmup'] < 1:
        raise ValueError('Use >=4 chains, >=100 samples, and positive warmup')
    if config['calibration_replicates'] < 1 or not config['stress_dimensions']:
        raise ValueError('Calibration and stress cases are required')
    grouped = config.get('grouped_counts', {})
    if grouped:
        if (grouped['modes'] != ['shared', 'hierarchical'] or grouped['scrambles'] < 1
                or not grouped['totals'] or not grouped['concentrations']
                or min(grouped['totals']) < 1 or min(grouped['concentrations']) <= 0
                or not any(n >= grouped['gated_bank_size'] for n in grouped['bank_sizes'])):
            raise ValueError('Invalid grouped-count stress configuration')
    for size in [config['bank_size'], *config['stress_bank_sizes'], *grouped.get('bank_sizes', [])]:
        if size < 1 or size & (size-1):
            raise ValueError('Bank sizes must be powers of two')
    return config


def source_hashes(root):
    files = []
    for directory in ['src', 'examples', 'tests', 'validation', 'hpc']:
        files.extend(p for p in (root/directory).rglob('*')
                     if p.is_file() and '__pycache__' not in p.parts and not p.name.startswith('.'))
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def manifest(root, config_path, output):
    config = load_config(config_path)
    output.mkdir(parents=True, exist_ok=False)
    record = dict(schema_version=1, config=config, config_sha256=digest(config),
                  tasks=tasks(config), sources=source_hashes(root))
    record['manifest_sha256'] = digest(record)
    (output/'manifest.json').write_text(json.dumps(record, indent=2)+'\n')
    print(len(record['tasks']))


def verify_record(record):
    expected = record['manifest_sha256']
    if digest({k: v for k, v in record.items() if k != 'manifest_sha256'}) != expected:
        raise ValueError('Manifest checksum mismatch')
    if digest(record['config']) != record['config_sha256']:
        raise ValueError('Configuration checksum mismatch')


def verify_manifest(record, root):
    verify_record(record)
    for name, expected_hash in record['sources'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f'Staged source changed: {name}')


def run_task(root, manifest_path, index, output):
    import importlib.metadata
    import jax
    import numpy as np
    from .cases import calibration, stress

    record = json.loads(manifest_path.read_text())
    verify_manifest(record, root)
    jax.config.update('jax_enable_x64', True)
    task = record['tasks'][index]
    folder = output/f'task_{index:03d}'
    folder.mkdir(parents=True, exist_ok=False)
    if task['kind'] == 'calibration':
        report = calibration(record['config'], task['replicate'], folder)
    elif task['kind'] == 'stress':
        report = stress(record['config'], task['dimension'], folder)
    elif task['kind'] == 'grouped_counts':
        from .grouped_counts import stress as grouped_stress
        report = grouped_stress(record['config'], task['mode'], folder)
    else:
        raise ValueError(f'Unknown validation task: {task}')
    report.update(task=task, manifest_sha256=record['manifest_sha256'],
                  environment=dict(python=sys.version, numpy=np.__version__, jax=jax.__version__,
                                   numpyro=importlib.metadata.version('numpyro'),
                                   numpyro_source=importlib.metadata.distribution('numpyro').read_text('direct_url.json'),
                                   devices=[str(d) for d in jax.devices()]))
    temporary = folder/'report.json.tmp'
    temporary.write_text(json.dumps(report, indent=2)+'\n')
    temporary.replace(folder/'report.json')


def assess(calibration, stress, config, grouped_counts=None):
    """Predeclared regression gates; challenging integration cases remain visible."""
    from scipy.stats import binomtest
    failures, coverage = [], []
    gates = config['gates']
    expected_replicates = set(range(config['calibration_replicates']))
    if (len(calibration) != len(expected_replicates)
            or {r['replicate'] for r in calibration} != expected_replicates):
        failures.append('missing_or_duplicate_calibration_replicates')
    if len(stress) != len(config['stress_dimensions']) or {r['dimension'] for r in stress} != set(config['stress_dimensions']):
        failures.append('missing_or_duplicate_stress_dimensions')
    for r in calibration:
        for name in ['analytic', 'integrated']:
            fit = r['fits'][name]
            healthy = (fit['all_finite'] and math.isfinite(fit['split_rhat_max'])
                       and fit['split_rhat_max'] <= gates['max_rhat']
                       and math.isfinite(fit['standard_ess_min']) and fit['standard_ess_min'] >= gates['min_ess']
                       and fit['divergences'] == 0 and fit['tree_depth_hits'] == 0)
            if not healthy:
                failures.append(f'calibration_{r["replicate"]}/{name}: MCMC diagnostics')
        for metric, limit in [('max_mean_shift_in_reference_sd', 'max_mean_shift_sd'),
                              ('max_relative_sd_change', 'max_relative_sd_change')]:
            value = r['agreement'][metric]
            if not math.isfinite(value) or value > gates[limit]:
                failures.append(f'calibration_{r["replicate"]}: {metric}')
    if calibration:
        # Two methods, two coordinates, and two interval levels: eight tests.
        threshold = gates['coverage_family_alpha']/8
        for method in ['analytic', 'integrated']:
            for probability in [.5, .9]:
                for coordinate in range(2):
                    count = sum(r['fits'][method]['coverage'][str(probability)][coordinate] for r in calibration)
                    test = binomtest(count, len(calibration), probability)
                    interval = test.proportion_ci(confidence_level=.95)
                    coverage.append(dict(method=method, probability=probability, coordinate=coordinate,
                                         covered=count, total=len(calibration), empirical=count/len(calibration),
                                         binomial_p=test.pvalue, coverage_ci_95=[interval.low, interval.high]))
                    if test.pvalue < threshold:
                        failures.append(f'{method}: {probability} coverage, coordinate {coordinate}')
    if len(calibration) < 32:
        failures.append('insufficient_replicates_for_default_calibration_screen')
    rows = [row for r in stress for row in r['rows']]
    expected_rows = (len(config['stress_dimensions'])*len(config['stress_visits'])*len(config['stress_measurement_sd'])
                     *len(config['stress_eligibility_width'])*len(config['stress_bank_sizes'])*config['stress_scrambles'])
    if len(rows) != expected_rows:
        failures.append('missing_stress_cases')
    for row in rows:
        if not math.isfinite(row['max_log_ratio_error']) or not math.isfinite(row['min_effective_candidates']):
            failures.append(f'stress dimension {row["dimension"]} case {row["case"]}: nonfinite result')
        elif row['benign'] and row['max_log_ratio_error'] > gates['benign_log_ratio_error']:
            failures.append(f'stress dimension {row["dimension"]} case {row["case"]}: benign accuracy')
    if not any(row['benign'] for row in rows):
        failures.append('missing_benign_accuracy_checks')
    grouped_counts = grouped_counts or []
    settings = config.get('grouped_counts', {})
    expected_modes = settings.get('modes', [])
    if (len(grouped_counts) != len(expected_modes)
            or {r['mode'] for r in grouped_counts} != set(expected_modes)):
        failures.append('missing_or_duplicate_grouped_count_modes')
    grouped_rows = [row for report in grouped_counts for row in report['rows']]
    if settings:
        expected = {(m, k, n, size, scramble) for m in expected_modes
                    for k in settings['concentrations'] for n in settings['totals']
                    for size in settings['bank_sizes'] for scramble in range(settings['scrambles'])}
        actual = {(r['mode'], r['concentration'], r['total'], r['bank_size'], r['scramble']) for r in grouped_rows}
        if len(grouped_rows) != len(expected) or actual != expected:
            failures.append('missing_or_duplicate_grouped_count_cases')
        for row in grouped_rows:
            error = row['max_log_ratio_error']
            if (not math.isfinite(error) or not math.isfinite(row['min_effective_candidates'])
                    or (row['bank_size'] >= settings['gated_bank_size'] and error > gates['benign_log_ratio_error'])):
                failures.append(f'grouped_counts {row["mode"]}: integration accuracy')
    return dict(passed=not failures, failures=failures, coverage=coverage,
                grouped_count_cases=len(grouped_rows),
                stress_cases=len(rows), inadequate_stress_cases=sum(not r['adequate'] for r in rows))


def summarize(manifest_path, output):
    record = json.loads(manifest_path.read_text())
    verify_record(record)
    reports, missing = [], []
    for index, task in enumerate(record['tasks']):
        path = output/f'task_{index:03d}'/'report.json'
        if not path.exists():
            missing.append(index)
            continue
        report = json.loads(path.read_text())
        if report['manifest_sha256'] != record['manifest_sha256'] or report['task'] != task:
            raise ValueError(f'Incompatible task report: {path}')
        reports.append(report)
    calibration = [r for r in reports if r['kind'] == 'calibration']
    stress = [r for r in reports if r['kind'] == 'stress']
    grouped_counts = [r for r in reports if r['kind'] == 'grouped_counts']
    assessment = assess(calibration, stress, record['config'], grouped_counts)
    if missing:
        assessment['passed'] = False
        assessment['failures'].append(f'missing task reports: {missing}')
    result = dict(manifest_sha256=record['manifest_sha256'], config=record['config'],
                  assessment=assessment, tasks=reports)
    output.mkdir(parents=True, exist_ok=True)
    (output/'report.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# Synthetic inference validation', '',
             f"Regression verdict: **{'PASS' if assessment['passed'] else 'FAIL / INCOMPLETE'}**.", '',
             f"Completed {len(calibration)}/{record['config']['calibration_replicates']} prior-predictive calibration datasets "
             f"and {len(stress)}/{len(record['config']['stress_dimensions'])} stress dimensions.", '',
             'Population truths are drawn from the same standard-normal prior used in inference. '
             'Independent streams generate observations, candidate banks, and each sampler fit. '
             'Coverage is measured across independent datasets; posterior draws within chains are not treated as independent replicates.', '',
             '| Likelihood | Interval | Coordinate | Covered | Coverage 95% CI |',
             '| --- | ---: | ---: | ---: | --- |']
    for row in assessment['coverage']:
        low, high = row['coverage_ci_95']
        lines.append(f"| {row['method']} | {row['probability']:.0%} | {row['coordinate']} | {row['covered']}/{row['total']} | {low:.1%}–{high:.1%} |")
    lines += ['', 'Coverage gates use exact two-sided binomial tests with a family-level alpha of 0.01 '
              'across the eight comparisons. Thirty-two datasets give a coarse calibration screen, not precise '
              'coverage assurance. Rank/CDF summaries are descriptive because MCMC draws are correlated.', '',
              '## Integration stress', '',
              '| Latent dimensions | Cases above log-ratio tolerance | Worst error | Lowest candidate support |',
              '| --- | ---: | ---: | ---: |']
    for report in stress:
        rows = report['rows']
        lines.append(f"| {report['dimension']} | {sum(not r['adequate'] for r in rows)}/{len(rows)} | "
                     f"{max(r['max_log_ratio_error'] for r in rows):.4g} | {min(r['min_effective_candidates'] for r in rows):.2f} |")
    lines += ['', '## Grouped count integration', '',
              '| Concentration mode | Cases | Worst log-ratio error |', '| --- | ---: | ---: |']
    for report in grouped_counts:
        lines.append(f'| {report["mode"]} | {len(report["rows"])} | '
                     f'{max((r["max_log_ratio_error"] for r in report["rows"]), default=float("nan")):.4g} |')
    lines += ['', 'Grouped counts use independent adaptive quadrature over a logistic-normal population, '
              'with nine donors and three or four regions per donor. Concentrations are fixed at each '
              'probe, including donor-specific values in hierarchical mode. This checks likelihood integration, '
              'not hyperparameter recovery or repeated-simulation calibration.', '',
              'Stress adequacy uses a maximum absolute log-likelihood-ratio error of 0.1 against an analytic '
              'selected-Gaussian reference. These fixed-point checks include deliberately concentrated cases. '
              'A suite PASS requires finite results and accuracy in the predeclared benign cases; it does not '
              'certify every stress case or make 8,192 candidates universally sufficient.', '', '## Failures', '']
    lines += [f'- {failure}' for failure in assessment['failures']] or ['None.']
    (output/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(assessment, indent=2))
    return 0 if assessment['passed'] else 1


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('fast')
    plan = commands.add_parser('manifest')
    plan.add_argument('--config', type=Path, default=root/'validation/default.json')
    plan.add_argument('--output', type=Path, required=True)
    task = commands.add_parser('task')
    task.add_argument('--manifest', type=Path, default=Path('manifest.json'))
    task.add_argument('--index', type=int, required=True)
    task.add_argument('--output', type=Path, default=Path('results'))
    summary = commands.add_parser('summarize')
    summary.add_argument('--manifest', type=Path, default=Path('manifest.json'))
    summary.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    if args.command == 'fast':
        env = dict(os.environ, JAX_ENABLE_X64='true', JAX_PLATFORMS='cpu',
                   PYTHONPATH=os.pathsep.join([str(root), str(root/'src'), str(root/'examples')]))
        return subprocess.call([sys.executable, '-m', 'unittest', 'discover', '-s', str(root/'tests')], cwd=root, env=env)
    if args.command == 'manifest':
        manifest(root, args.config, args.output)
    elif args.command == 'task':
        run_task(root, args.manifest, args.index, args.output)
    else:
        return summarize(args.manifest, args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
