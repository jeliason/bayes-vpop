"""Kirschner--Panetta mixed-evidence benchmark using local paper assets.

The paper checkout is read-only. Exact ODE synthetic data are independent of the
fixed fitting bank. No emulator training or summary-based reduction is performed.
"""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin
from numpyro.infer import AIES, MCMC, init_to_uniform

from bayes_vpop import make_model
from bayes_vpop.cohorts import (bootstrap_moments, cohort_log_likelihood, weighted_resample_indices,
                                weighted_mean_moments)
from bayes_vpop.integration import gaussian_base_draws, normalized_log_weights, population_log_likelihood
from bayes_vpop.observations import (validate_measurements, gaussian_patient_log_likelihood)

if __package__:
    from .sampler_checks import check_aies_complementary_update
else:
    from sampler_checks import check_aies_complementary_update


def mean_observation_moments(moments, scale, n):
    """Independent Gaussian observation noise adds diag(scale**2/n) to a mean.

    Valid for identity-transformed means on the declared observation scale, not
    arbitrary summaries or nonlinear transformations applied after averaging.
    """
    mean, covariance = moments
    return mean, covariance + jnp.diag(jnp.asarray(scale)**2 / n)


def fit_diagnostics(draws):
    """Compare independent ensembles without treating interacting walkers as chains."""
    # (independent ensembles, walkers, iterations, coordinates)
    means = draws.mean(axis=(1, 2))
    pooled = draws.reshape(-1, draws.shape[-1])
    sd = pooled.std(axis=0)
    half = draws.shape[2] // 2
    drift = (draws[:, :, half:].mean(axis=(1, 2)) - draws[:, :, :half].mean(axis=(1, 2)))
    # For each fixed walker index, only distinct ensembles supply independent
    # chains. Walker indices are trailing dimensions, never pooled as chains.
    independent_series = draws.transpose(0, 2, 1, 3)
    rhat = split_gelman_rubin(independent_series)
    ess = effective_sample_size(independent_series)
    return {
        'mean': pooled.mean(axis=0).tolist(),
        'sd': sd.tolist(),
        'interval_90': np.quantile(pooled, [.05, .95], axis=0).tolist(),
        'max_ensemble_mean_gap_in_posterior_sd': float(np.max(np.ptp(means, axis=0) / sd)),
        'max_half_run_drift_in_posterior_sd': float(np.max(np.abs(drift) / sd)),
        'fraction_walkers_with_movement': float(np.mean(np.any(np.diff(draws, axis=2) != 0, axis=(2, 3)))),
        'all_finite': bool(np.isfinite(draws).all()),
        'fixed_walker_split_rhat_median': float(np.median(rhat)),
        'fixed_walker_split_rhat_max': float(np.max(rhat)),
        'fixed_walker_ess_min': float(np.min(ess)),
    }


def write_summary(report, output):
    """Write a readable companion to the full numerical report."""
    settings = report['settings']
    lines = [
        '# Kirschner–Panetta mixed-evidence benchmark', '',
        f"Independent studies: {settings['ipd_n']} IPD patients and an aggregate mean from "
        f"{settings['aggregate_n']} other patients. Exact ODE data; emulator-based inference.", '',
        'Both studies observe effector and tumor cells at day 15 on the log10(1+state) '
        'scale, with Gaussian observation SD 0.10. IPD uses untreated outputs and the '
        "paper's enrollment probability; aggregate data use adoptive treatment and its complementary enrollment probability.", '',
        f"Each fit: {settings['ensembles']} independent ensembles, {settings['walkers']} walkers, "
        f"{settings['warmup']} warmup and {settings['samples']} retained iterations. "
        'All 16 population coordinates are inferred with AIES differential-evolution moves.', '',
        f"Aggregate moments: {settings.get('aggregate_method', 'bootstrap')}; candidate bank: {settings.get('bank_method', 'random')}.", '',
        '## Sampling diagnostics', '',
        '| Fit | Ensemble mean gap / posterior SD (max) | Split R-hat (median / max) | ESS (min) |',
        '| --- | ---: | ---: | ---: |',
    ]
    for key, fit in report['fits'].items():
        lines.append(f"| {key} | {fit['max_ensemble_mean_gap_in_posterior_sd']:.3f} | "
                     f"{fit['fixed_walker_split_rhat_median']:.3f} / {fit['fixed_walker_split_rhat_max']:.3f} | "
                     f"{fit['fixed_walker_ess_min']:.1f} |")
    lines += ['', 'R-hat and ESS use each fixed walker index across independent ensembles. '
              'The table summarizes these diagnostics across walker-coordinate pairs. '
              'Walkers within one ensemble are not counted as independent chains. '
              'Large R-hat or low ESS preclude claiming adequate mixing from this run.', '',
              '## Preliminary population-parameter comparison', '',
              'The growth-rate parameter r2 drives the selection rule. The two standardized '
              'coordinates below each have prior SD 1; full results for all 16 coordinates are in report.json.', '',
              '| Evidence | Growth-rate center SD | Growth-rate width-coordinate SD |',
              '| --- | ---: | ---: |']
    for mode in ['ipd', 'aggregate', 'combined']:
        fit = report['fits'][f'base_{mode}']
        lines.append(f"| {mode} | {fit['sd'][2]:.3f} | {fit['sd'][10]:.3f} |")
    lines += ['', 'These estimates remain conditional on the mixing and integration limitations above and below.', '',
              '## Bank sensitivity', '']
    for bank, values in report['bank_sensitivity'].items():
        lines.append(f"- {bank}: maximum population-coordinate mean shift = "
                     f"{values['max_mean_shift_in_baseline_posterior_sd']:.3f} baseline posterior SD; "
                     f"maximum relative SD change = {values['max_relative_sd_change']:.1%}.")
    lines += ['', 'Bank changes and finite-chain error can both shift posterior estimates. '
              'A single doubling and seed change do not prove integration convergence. '
              'Direct mean moments have no bootstrap randomness. Bootstrap-mode fits require a separate bootstrap sensitivity check.', '',
              '## Scope and limitations', '',
              '- Analytic Gaussian tests verify independent likelihood addition and cohort-size scaling, '
              'including observation noise in both evidence paths.',
              '- Emulator errors on generated data patients are recorded in report.json; '
              'these are not a posterior-wide surrogate validation.',
              '- These data are synthetic; the observation scale and selection rules are benchmark choices.',
              '- The preflight sampler regression must pass. Earlier outputs marked INVALID_MCMC.md must not be interpreted.',
              '- Complete parameter means, SDs, intervals, diagnostics, settings, and external source hashes are in report.json.', '']
    (output / 'SUMMARY.md').write_text('\n'.join(lines))


def integration_audit(evaluate, args, report):
    """Compare likelihood ratios at identical coordinates without running MCMC."""
    rng = np.random.default_rng(args.seed + 20)
    if args.audit_posterior:
        with np.load(args.audit_posterior) as data:
            pool = data['draws'].reshape(-1, 16)
        points = pool[rng.choice(len(pool), 12, replace=False)]
    else:
        points = rng.normal(scale=.4, size=(12, 16))
    points = np.vstack([np.zeros(16), points])
    calculate = jax.jit(lambda q, bank: evaluate(q[:8], q[8:], bank))

    def assess(size, seed, method):
        bank = jnp.asarray(gaussian_base_draws(size, 8, seed, method))
        values, support = zip(*(calculate(jnp.asarray(q), bank) for q in points))
        return np.asarray(values), np.asarray(support)

    reference_size = 131072
    references = np.stack([assess(reference_size, args.seed + 500 + i, 'sobol')[0] for i in range(2)])
    reference_delta = references - references[:, :1, :]
    target = reference_delta.mean(axis=0)
    rows = []
    raw = {'points': points, 'reference_likelihoods': references}
    for method in ['random', 'sobol']:
        for size in [1024, 2048, 4096, 8192]:
            errors, supports = [], []
            for replicate in range(4):
                values, support = assess(size, args.seed + 30 + replicate, method)
                delta = values - values[:1]
                errors.append(delta - target)
                supports.append(support)
                raw[f'{method}_{size}_{replicate}'] = values
            errors, supports = np.asarray(errors), np.asarray(supports)
            combined_error = errors.sum(axis=-1)
            row = {'method': method, 'size': size,
                   'ipd_delta_rmse': float(np.sqrt(np.mean(errors[:, 1:, 0]**2))),
                   'aggregate_delta_rmse': float(np.sqrt(np.mean(errors[:, 1:, 1]**2))),
                   'combined_delta_rmse': float(np.sqrt(np.mean(combined_error[:, 1:]**2))),
                   'max_absolute_combined_delta_error': float(np.max(np.abs(combined_error[:, 1:]))),
                   'minimum_effective_candidates': float(supports.min()),
                   'median_effective_candidates': float(np.median(supports))}
            rows.append(row)
            print(f"{method}/{size}: combined log-ratio RMSE {row['combined_delta_rmse']:.4f}", flush=True)

    # A directional derivative check includes changes in eligibility and its normalizer.
    bank = jnp.asarray(gaussian_base_draws(4096, 8, args.seed + 30, 'sobol'))
    total = lambda q: calculate(q, bank)[0].sum()
    gradient = jax.jit(jax.grad(total))
    checks = []
    for q in points[:3]:
        direction = rng.normal(size=16)
        direction /= np.linalg.norm(direction)
        auto = float(jnp.dot(gradient(jnp.asarray(q)), direction))
        step = 1e-4
        finite = float((total(q + step * direction) - total(q - step * direction)) / (2 * step))
        checks.append({'autodiff': auto, 'finite_difference': finite, 'absolute_error': abs(auto - finite)})
    report['integration_audit'] = {
        'reference_size': reference_size, 'reference_scrambles': 2, 'points': len(points),
        'reference_max_log_ratio_disagreement': float(np.max(np.abs(reference_delta[0].sum(-1) - reference_delta[1].sum(-1)))),
        'rows': rows, 'directional_gradient_checks': checks,
        'interpretation': 'Errors are relative to the mean of two finite Sobol reference estimates, not exact likelihoods. No MCMC is run.',
    }
    np.savez_compressed(args.output / 'integration_values.npz', **raw)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2))
    lines = ['# Fixed-point integration audit', '',
             'Direct eligibility-weighted aggregate mean moments; identical parameter points and data for every bank.', '',
             'Errors compare log-likelihood differences from the truth-coordinate anchor against two independent 131,072-candidate Sobol references.', '',
             '| Bank | Candidates | IPD RMSE | Aggregate RMSE | Combined RMSE | Minimum effective candidates |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        lines.append(f"| {row['method']} | {row['size']} | {row['ipd_delta_rmse']:.4f} | "
                     f"{row['aggregate_delta_rmse']:.4f} | {row['combined_delta_rmse']:.4f} | {row['minimum_effective_candidates']:.1f} |")
    lines += ['', f"Reference maximum log-ratio disagreement: {report['integration_audit']['reference_max_log_ratio_disagreement']:.4f}.", '',
              f"Maximum directional gradient-check error: {max(c['absolute_error'] for c in checks):.3g}.", '',
              'Effective candidate counts describe support for individual records, not MCMC effective sample size or the real cohort size.',
              'These local checks do not establish posterior-wide integration accuracy or NUTS performance. Reference-bank error remains.', '']
    (args.output / 'SUMMARY.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    for name, default in [('patients', 8192), ('bootstraps', 128), ('warmup', 300),
                          ('samples', 300), ('walkers', 40), ('ensembles', 2),
                          ('ipd-n', 8), ('aggregate-n', 30), ('seed', 20260915)]:
        parser.add_argument('--' + name, type=int, default=default)
    parser.add_argument('--bank-method', choices=['sobol', 'random'], default='sobol')
    parser.add_argument('--aggregate-method', choices=['direct', 'bootstrap'], default='direct')
    parser.add_argument('--integration-check', action='store_true')
    parser.add_argument('--audit-posterior', type=Path)
    parser.add_argument('--compare-samplers', action='store_true')
    parser.add_argument('--comparison-bank', choices=['base', 'independent'])
    parser.add_argument('--comparison-sampler', choices=['nuts', 'aies'])
    parser.add_argument('--observations', type=Path)
    parser.add_argument('--nuts-chains', type=int, default=4)
    parser.add_argument('--target-accept', type=float, default=.9)
    parser.add_argument('--max-tree-depth', type=int, default=9)
    parser.add_argument('--progress', action='store_true')
    args = parser.parse_args()
    if (args.comparison_bank or args.comparison_sampler) and not args.compare_samplers:
        parser.error('Comparison filters require --compare-samplers.')
    if (min(args.patients, args.bootstraps, args.samples, args.warmup, args.ipd_n,
            args.aggregate_n) < 2 or args.samples < 4 or args.ensembles < 2
            or args.walkers < 32 or args.walkers % 2):
        parser.error('Use sizes >= 2, samples >= 4, >= 2 ensembles, and even walkers >= 32.')
    if args.integration_check and args.compare_samplers:
        parser.error('Choose integration-check or compare-samplers.')
    if args.compare_samplers and (args.aggregate_method != 'direct' or args.bank_method != 'sobol'):
        parser.error('Sampler comparisons require direct moments and Sobol banks.')
    if args.compare_samplers and (args.nuts_chains < 2 or args.samples < 100
                                 or not 0 < args.target_accept < 1 or args.max_tree_depth < 1):
        parser.error('Use >= 2 NUTS chains, >= 100 draws, 0 < target-accept < 1, and positive tree depth.')
    if args.integration_check or args.compare_samplers:
        jax.config.update('jax_enable_x64', True)
    if not args.integration_check:
        check_aies_complementary_update()
    if args.bank_method == 'sobol' and args.patients & (args.patients - 1):
        parser.error('Sobol patient-bank size must be a power of two.')
    args.paper_root = args.paper_root.resolve()
    sys.path.insert(0, str(args.paper_root))
    from small_benchmark import (OUTPUT_LABELS, draw_patients, load_design,
                                 standardized_population_parameters, transformed_states)
    from small_emulator import load, predict
    from tools.check_small_eligibility import eligibility

    args.output.mkdir(parents=True, exist_ok=False)
    emulator_path = args.paper_root / 'artifacts/small_model/emulator.npz'
    emulator = load(emulator_path)
    design = load_design(args.paper_root / 'config/evaluation.json')
    reference, _ = standardized_population_parameters(np.zeros(8), np.zeros(8))
    reference = jnp.asarray(reference)
    scale = jnp.array([.10, .10])  # Explicit synthetic SD on the log10(1+state) scale.
    columns = {label: i for i, label in enumerate(OUTPUT_LABELS)}
    ipd_columns = [columns[('untreated', 15., state)] for state in ('effector_cells', 'tumor_cells')]
    aggregate_columns = [columns[('adoptive', 15., state)] for state in ('effector_cells', 'tumor_cells')]

    def study_weights(log_theta, study):
        probability = eligibility(log_theta)
        # Study A uses the paper's enrollment rule; study B reverses selection.
        return probability if study == 'ipd' else 1 - probability

    rng = np.random.default_rng(args.seed)

    def synthetic_study(n, study, scenario):
        accepted = []
        while sum(len(chunk) for chunk in accepted) < n:
            theta = draw_patients(design, 'reference', max(256, n * 2), rng)
            keep = rng.random(len(theta)) < np.asarray(study_weights(jnp.log(theta), study))
            accepted.append(theta[keep])
        theta = np.concatenate(accepted)[:n]
        exact = transformed_states(design, theta, scenario, 15.)[:, :2]
        measured = exact + rng.normal(size=exact.shape) * np.asarray(scale)
        cols = ipd_columns if study == 'ipd' else aggregate_columns
        approximation = np.asarray(predict(emulator, jnp.log(theta)))[:, cols]
        return measured, {'rmse': np.sqrt(np.mean((exact - approximation)**2, axis=0)).tolist(),
                          'max_absolute_error': np.max(np.abs(exact - approximation), axis=0).tolist()}

    ipd, ipd_error = synthetic_study(args.ipd_n, 'ipd', 'untreated')
    aggregate, aggregate_error = synthetic_study(args.aggregate_n, 'aggregate', 'adoptive')
    aggregate_mean = aggregate.mean(axis=0)
    if args.observations:
        with np.load(args.observations) as data:
            np.testing.assert_allclose(data['ipd'], ipd, atol=1e-6, rtol=1e-6)
            np.testing.assert_allclose(data['aggregate_mean'], aggregate_mean, atol=1e-6, rtol=1e-6)
            if int(data['aggregate_n']) != args.aggregate_n:
                raise ValueError('Saved aggregate cohort size differs from the design.')
            ipd = data['ipd'].copy()
            aggregate_mean = data['aggregate_mean'].copy()
            scale = jnp.asarray(data['measurement_scale'])
    values = jnp.asarray(ipd)
    validate_measurements(values)
    cohort = {'n': args.aggregate_n,
              'statistics': [{'observable': k, 'type': 'mean', 'transform': 'identity'} for k in range(2)],
              'observed_stats_transformed': jnp.asarray(aggregate_mean)}
    np.savez(args.output / 'observations.npz', ipd=ipd, aggregate_mean=aggregate_mean,
             aggregate_n=args.aggregate_n, measurement_scale=np.asarray(scale))
    # Only the optional bootstrap path needs fixed resampling uniforms.
    uniforms = (jnp.asarray(np.random.default_rng(args.seed + 1).random((args.bootstraps, args.aggregate_n)))
                if args.aggregate_method == 'bootstrap' else None)

    def evaluate(z_mu, z_w, noise):
        theta = reference + .4 * z_mu + .30 * jnp.exp(.35 * z_w) * noise
        y = predict(emulator, theta)
        ipd_weights = study_weights(theta, 'ipd')
        aggregate_weights = study_weights(theta, 'aggregate')
        conditional = gaussian_patient_log_likelihood(values, y[:, ipd_columns], scale)
        ipd_ll = population_log_likelihood(conditional, ipd_weights)
        if args.aggregate_method == 'direct':
            noisy_moments = weighted_mean_moments(
                y[:, aggregate_columns], args.aggregate_n, aggregate_weights, jnp.diag(scale**2))
        else:
            indices = weighted_resample_indices(aggregate_weights, uniforms)
            moments = bootstrap_moments([cohort], y[:, aggregate_columns], [indices])[0]
            noisy_moments = mean_observation_moments(moments, scale, args.aggregate_n)
        aggregate_ll = cohort_log_likelihood([cohort], [noisy_moments])
        aggregate_ll = jnp.where(jnp.isfinite(aggregate_ll), aggregate_ll, -jnp.inf)
        # Effective candidate support AFTER considering each patient's measurements.
        log_support = conditional + normalized_log_weights(ipd_weights)
        log_support -= jax.scipy.special.logsumexp(log_support, axis=1, keepdims=True)
        effective_candidates = jnp.exp(-jax.scipy.special.logsumexp(2 * log_support, axis=1))
        return jnp.stack([ipd_ll, aggregate_ll]), effective_candidates

    def components(size, seed):
        noise = jnp.asarray(gaussian_base_draws(size, 8, seed, args.bank_method))
        return lambda z_mu, z_w: evaluate(z_mu, z_w, noise)[0]

    banks = [('base', args.patients, args.seed + 2),
             ('double', 2 * args.patients, args.seed + 2),
             ('independent', args.patients, args.seed + 3)]
    report = {
        'settings': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'jax_version': jax.__version__,
        'numpyro_version': numpyro.__version__,
        'numpyro_source': importlib.metadata.distribution('numpyro').read_text('direct_url.json'),
        'observation_scale': 'log10(1+state)', 'measurement_sd': np.asarray(scale).tolist(),
        'truth_coordinates': [0.] * 16,
        'eligibility': {'ipd': 'paper sigmoid rule', 'aggregate': 'one minus paper sigmoid rule'},
        'emulator_error_on_exact_data_patients': {'ipd': ipd_error, 'aggregate': aggregate_error},
        'provenance_sha256': {str(p.relative_to(args.paper_root)): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in [emulator_path, args.paper_root / 'small_model.py',
                                       args.paper_root / 'small_emulator.py', args.paper_root / 'small_benchmark.py',
                                       args.paper_root / 'tools/check_small_eligibility.py',
                                       args.paper_root / 'config/evaluation.json']},
        'fits': {},
        'interpretation': 'Pilot diagnostics, not proof of convergence. Walkers interact; ensemble agreement and drift are descriptive.',
    }
    if args.integration_check:
        if args.aggregate_method != 'direct':
            parser.error('Integration checks use direct aggregate means to isolate candidate-bank error.')
        integration_audit(evaluate, args, report)
        return
    if args.compare_samplers:
        if __package__:
            from .compare_mixed_samplers import compare_samplers
        else:
            from compare_mixed_samplers import compare_samplers
        compare_samplers(components, args, report)
        return

    saved = {}
    for bank, size, seed in banks:
        bank_evaluate = components(size, seed)
        at_truth = np.asarray(jax.jit(bank_evaluate)(jnp.zeros(8), jnp.zeros(8)))
        report.setdefault('log_likelihood_at_truth', {})[bank] = at_truth.tolist()
        modes = ['ipd', 'aggregate', 'combined'] if bank == 'base' else ['combined']
        for mode in modes:
            def likelihood(mu, w):
                terms = bank_evaluate(mu, w)
                return terms.sum() if mode == 'combined' else terms[0 if mode == 'ipd' else 1]
            model = make_model(likelihood, 8)
            ensembles = []
            started = time.perf_counter()
            for ensemble in range(args.ensembles):
                kernel = AIES(model, moves={AIES.DEMove(): 1.}, init_strategy=init_to_uniform(radius=.5))
                sampler = MCMC(kernel, num_warmup=args.warmup, num_samples=args.samples,
                               num_chains=args.walkers, chain_method='vectorized', progress_bar=False)
                sampler.run(jax.random.PRNGKey(args.seed + 100 + ensemble))
                samples = sampler.get_samples(group_by_chain=True)
                draws = np.concatenate([np.asarray(samples['z_mu']), np.asarray(samples['z_w'])], axis=-1)
                ensembles.append(draws)
                print(f'{bank}/{mode}: ensemble {ensemble + 1} finished', flush=True)
            draws = np.stack(ensembles)
            key = f'{bank}_{mode}'
            np.savez_compressed(args.output / f'{key}.npz', draws=draws)
            saved[key] = draws
            report['fits'][key] = fit_diagnostics(draws) | {'seconds': time.perf_counter() - started}
            (args.output / 'report.json').write_text(json.dumps(report, indent=2))
    baseline = saved['base_combined'].reshape(-1, 16)
    report['bank_sensitivity'] = {
        bank: {'max_mean_shift_in_baseline_posterior_sd': float(np.max(np.abs(
            saved[f'{bank}_combined'].reshape(-1, 16).mean(axis=0) - baseline.mean(axis=0)
        ) / baseline.std(axis=0))),
               'max_relative_sd_change': float(np.max(np.abs(
                   saved[f'{bank}_combined'].reshape(-1, 16).std(axis=0) / baseline.std(axis=0) - 1
               )))} for bank in ['double', 'independent']
    }
    (args.output / 'report.json').write_text(json.dumps(report, indent=2))
    write_summary(report, args.output)
    print('Saved', args.output / 'report.json', flush=True)


if __name__ == '__main__':
    main()
