"""NUTS/AIES comparison on identical mixed-evidence likelihoods and banks."""

import json
import time

import jax
import numpy as np
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin
from numpyro.infer import AIES, MCMC, NUTS, init_to_uniform

from bayes_vpop import make_model


def mean_efficiency(draws, seconds, ensemble=False):
    """Batch-means MCSE of posterior means, including within-ensemble dependence.

    AIES: (ensembles, walkers, draws, coordinates); NUTS: (chains, draws, coordinates).
    Average interacting walkers before forming time batches. Effective sample
    counts here are estimates for means, not rank-based bulk/tail ESS. Timing
    includes initialization, compilation, warmup, and retained sampling.
    """
    series = draws.mean(axis=1) if ensemble else draws
    n = series.shape[1]
    batch_length = max(10, int(np.sqrt(n)))
    batches = n // batch_length
    if batches < 2:
        raise ValueError('Need at least two time batches for mean-efficiency estimates')
    batch_means = series[:, :batches * batch_length].reshape(
        series.shape[0], batches, batch_length, series.shape[-1]).mean(axis=2)
    variance_of_mean = batch_means.var(axis=1, ddof=1).mean(axis=0) / (series.shape[0] * batches)
    posterior_variance = draws.reshape(-1, draws.shape[-1]).var(axis=0)
    ess = posterior_variance / variance_of_mean
    return {'batch_length': batch_length, 'batches_per_independent_run': batches,
            'mean_mcse': np.sqrt(variance_of_mean).tolist(), 'mean_ess': ess.tolist(),
            'min_mean_ess_per_second': float(np.min(ess) / seconds),
            'median_mean_ess_per_second': float(np.median(ess) / seconds)}


def summarize(draws, seconds, ensemble):
    pooled = draws.reshape(-1, draws.shape[-1])
    series = draws.transpose(0, 2, 1, 3) if ensemble else draws
    rhat = split_gelman_rubin(series)
    ess = effective_sample_size(series)
    return {'seconds': seconds, 'mean': pooled.mean(axis=0).tolist(),
            'sd': pooled.std(axis=0).tolist(),
            'interval_90': np.quantile(pooled, [.05, .95], axis=0).tolist(),
            'split_rhat_max': float(np.max(rhat)), 'split_rhat_median': float(np.median(rhat)),
            'standard_ess_min': float(np.min(ess)),
            'all_finite': bool(np.isfinite(draws).all()),
            'diagnostic_unit': 'fixed walker across independent ensembles' if ensemble else 'independent chain',
            **mean_efficiency(draws, seconds, ensemble)}


def difference(a, b):
    scale = np.asarray(a['sd'])
    delta = np.asarray(b['mean']) - a['mean']
    combined_mcse = np.sqrt(np.asarray(a['mean_mcse'])**2 + np.asarray(b['mean_mcse'])**2)
    return {'max_mean_shift_in_reference_sd': float(np.max(np.abs(delta) / scale)),
            'max_relative_sd_change': float(np.max(np.abs(np.asarray(b['sd']) / scale - 1))),
            'max_mean_shift_in_combined_mcse': float(np.max(np.abs(delta) / combined_mcse))}


def write_report(report, output):
    (output / 'report.json').write_text(json.dumps(report, indent=2))
    lines = ['# Combined-evidence sampler comparison', '',
             'Both samplers use identical saved observations, direct weighted aggregate moments, '
             'all 16 population coordinates, and the same fixed Sobol bank within each comparison.', '',
             '| Bank / sampler | Total seconds | R-hat max | Min estimated mean ESS/s | Divergences | Tree-depth hits |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name, fit in report['fits'].items():
        lines.append(f"| {name} | {fit['seconds']:.1f} | {fit['split_rhat_max']:.3f} | "
                     f"{fit['min_mean_ess_per_second']:.3f} | {fit.get('divergences', 'N/A')} | {fit.get('tree_depth_hits', 'N/A')} |")
    lines += ['', 'Runtime includes compilation, initialization, warmup, and retained sampling. '
              'AIES mean-ESS estimates use batch means of the ensemble-average series, so interacting '
              'walkers are not counted as independent chains. These finite-batch estimates may be optimistic '
              'if autocorrelation persists across batches; read them alongside R-hat and agreement.', '',
              'AIES R-hat is summarized over fixed walker positions across independent ensembles; '
              'NUTS R-hat uses independent chains. Their diagnostic units differ.', '', '## Posterior agreement', '']
    for name, value in report.get('comparisons', {}).items():
        lines.append(f"- {name}: maximum mean shift {value['max_mean_shift_in_reference_sd']:.3f} reference posterior SD; "
                     f"maximum SD change {value['max_relative_sd_change']:.1%}.")
    lines += ['', 'A change of candidate-bank seed checks numerical sensitivity, not correctness of '
              'the emulator, observation assumptions, or the Gaussian summary approximation.', '']
    (output / 'SUMMARY.md').write_text('\n'.join(lines))


def update_comparisons(report):
    """Compare available fits, including reports assembled from array tasks."""
    pairs = [(f'{bank}: NUTS vs AIES', f'{bank}_nuts', f'{bank}_aies')
             for bank in ['base', 'independent']]
    pairs += [(f'{name}: base vs independent bank', f'base_{name}', f'independent_{name}')
              for name in ['nuts', 'aies']]
    report['comparisons'] = {label: difference(report['fits'][a], report['fits'][b])
                             for label, a, b in pairs if a in report['fits'] and b in report['fits']}


def compare_samplers(components, args, report):
    report['interpretation'] = 'Same likelihood and bank for both samplers; finite-run comparison, not proof of convergence.'
    report['precision'] = 'float64'
    report['comparisons'] = {}
    for bank, seed in [('base', args.seed + 2), ('independent', args.seed + 3)]:
        if args.comparison_bank and bank != args.comparison_bank:
            continue
        evaluate = components(args.patients, seed)
        model = make_model(lambda mu, w: evaluate(mu, w).sum(), 8)
        for name in ['nuts', 'aies']:
            if args.comparison_sampler and name != args.comparison_sampler:
                continue
            if name == 'nuts':
                kernel = NUTS(model, dense_mass=True, target_accept_prob=args.target_accept,
                              max_tree_depth=args.max_tree_depth, init_strategy=init_to_uniform(radius=.5))
                repeats, walkers = args.nuts_chains, 1
                extras = ('diverging', 'num_steps', 'accept_prob')
            else:
                kernel = AIES(model, moves={AIES.DEMove(): 1.}, init_strategy=init_to_uniform(radius=.5))
                repeats, walkers, extras = args.ensembles, args.walkers, ()
            sampler = MCMC(kernel, num_warmup=args.warmup, num_samples=args.samples,
                           num_chains=walkers, chain_method='vectorized', progress_bar=args.progress)
            collected, extra = [], []
            started = time.perf_counter()
            for run in range(repeats):
                sampler.run(jax.random.PRNGKey(args.seed + (100 if name == 'aies' else 200) + run),
                            extra_fields=extras)
                samples = sampler.get_samples(group_by_chain=True)
                q = np.concatenate([np.asarray(samples['z_mu']), np.asarray(samples['z_w'])], axis=-1)
                collected.append(q[0] if name == 'nuts' else q)
                extra.append({k: np.asarray(v) for k, v in sampler.get_extra_fields(group_by_chain=True).items()})
                # Save completed independent runs even if a later run is interrupted.
                np.savez_compressed(args.output / f'{bank}_{name}_{run}.npz', draws=collected[-1], **extra[-1])
                print(f'{bank}/{name}: independent run {run + 1}/{repeats} finished ({time.perf_counter() - started:.1f}s)', flush=True)
            draws = np.stack(collected)
            seconds = time.perf_counter() - started
            fit = summarize(draws, seconds, name == 'aies')
            if name == 'nuts':
                steps = np.concatenate([x['num_steps'].ravel() for x in extra])
                fit.update(divergences=int(sum(x['diverging'].sum() for x in extra)),
                           tree_depth_hits=int(np.sum(steps >= 2**args.max_tree_depth - 1)),
                           mean_leapfrog_steps=float(steps.mean()),
                           mean_accept_prob=float(np.mean([x['accept_prob'].mean() for x in extra])))
            report['fits'][f'{bank}_{name}'] = fit
            np.savez_compressed(args.output / f'{bank}_{name}.npz', draws=draws)
            write_report(report, args.output)
        update_comparisons(report)
        write_report(report, args.output)
    update_comparisons(report)
    write_report(report, args.output)
