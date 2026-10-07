"""Assemble completed bank-sensitivity, recovery, and stress reports."""

import argparse
import json
from pathlib import Path

from compare_mixed_samplers import difference


def summarize(root):
    read = lambda name: json.loads((root/name/'report.json').read_text())
    bank_fits = {}
    for size in [2048, 8192, 32768]:
        for bank in ['base', 'independent']:
            report = read(f'bank_{size}_{bank}')
            bank_fits[f'{size}_{bank}'] = report['fits'][f'{bank}_nuts']
    comparisons = {}
    for size in [2048, 8192, 32768]:
        comparisons[f'{size}: independent scrambles'] = difference(bank_fits[f'{size}_base'], bank_fits[f'{size}_independent'])
        if size != 32768:
            for bank in ['base', 'independent']:
                comparisons[f'{size} vs 32768: {bank}'] = difference(bank_fits[f'32768_{bank}'], bank_fits[f'{size}_{bank}'])
    recovery = [read(f'recovery_{i}') for i in range(4)]
    stress = read('ipd_stress')
    counts = read('multinomial_recovery')
    result = dict(bank_fits=bank_fits, bank_comparisons=comparisons,
                  gaussian_recovery=recovery, ipd_stress=stress, multinomial_recovery=counts)
    (root/'report.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = ['# Population inference validation', '',
             'Rockfish CPU arrays. Kirschner–Panetta sensitivity uses the same saved ODE observations, '
             'direct aggregate-mean moments, four NUTS chains, 500 warmup and 1,500 retained iterations. '
             'Recovery uses four chains, 500 warmup and 1,000 retained iterations.', '',
             '## Candidate-bank sensitivity', '',
             '| Candidates / scramble | Max R-hat | Min ESS | Divergences | Tree-depth hits |',
             '| --- | ---: | ---: | ---: | ---: |']
    for name, fit in bank_fits.items():
        lines.append(f"| {name} | {fit['split_rhat_max']:.4f} | {fit['standard_ess_min']:.0f} | {fit['divergences']} | {fit['tree_depth_hits']} |")
    lines += ['', '| Comparison | Max mean shift / reference SD | Max relative SD change | Max mean shift / combined MCSE |',
              '| --- | ---: | ---: | ---: |']
    for name, d in comparisons.items():
        lines.append(f"| {name} | {d['max_mean_shift_in_reference_sd']:.3f} | {d['max_relative_sd_change']:.1%} | {d['max_mean_shift_in_combined_mcse']:.2f} |")
    lines += ['', 'The largest bank is a numerical reference, not an exact posterior. Differences include MCMC error; '
              'mean MCSE is estimated using finite batches and is not a simultaneous test across parameters.', '',
              '## Analytic Gaussian recovery', '',
              '| Replicate / method | Max R-hat | Truth in 90% interval (center, width) | Max integrated–analytic mean shift / SD |',
              '| --- | ---: | --- | ---: |']
    for i, r in enumerate(recovery):
        for name, fit in r['fits'].items():
            lines.append(f"| {i} / {name} | {fit['split_rhat_max']:.4f} | {fit['truth_in_90_interval']} | {r['integration_agreement']['max_mean_shift_in_reference_sd']:.3f} |")
    lines += ['', 'These four fixed-truth examples check recovery and agreement with an analytic likelihood; '
              'they do not estimate frequentist coverage or establish identifiability in the mechanistic model.', '',
              '## IPD integration stress', '',
              'Five parameter points, two scrambles, eight real patients, 1/4/12 linked measurements, '
              'measurement SD 0.05/0.20, and eligibility width 0.15/0.60. Each candidate bank has one latent dimension.', '',
              '| Candidates | Worst absolute log-likelihood-ratio error | Lowest effective candidate support |',
              '| --- | ---: | ---: |']
    for size in [2048, 8192, 32768]:
        rows = [r for r in stress['rows'] if r['candidates'] == size]
        lines.append(f"| {size} | {max(r['max_abs_delta_loglik_error'] for r in rows):.4g} | {min(r['min_effective_candidates'] for r in rows):.1f} |")
    lines += ['', 'The analytic Gaussian reference isolates integration error. This low-dimensional check '
              'does not certify concentrated records in an eight-dimensional population.', '',
              '## Multinomial recovery', '',
              'One logistic-normal synthetic population; 100 independent patients with 30–100 cells each. '
              'The two category counts form one joint record per patient. Cells are not independent population draws.', '']
    for name, fit in counts['fits'].items():
        lines.append(f"- {name}: max R-hat {fit['split_rhat_max']:.4f}; divergences {fit['divergences']}; truth in 90% intervals {fit['truth_in_90_interval']}.")
    d = counts['bank_agreement']
    lines += [f"- Independent-bank maximum mean shift: {d['max_mean_shift_in_reference_sd']:.3f} posterior SD.", '',
              'This validates the initial multinomial observation path; donor/ROI hierarchy, extra-multinomial variability, '
              'partially missing categories, and application-specific cell-state mappings need separate models.', '']
    (root/'SUMMARY.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    summarize(parser.parse_args().root)
