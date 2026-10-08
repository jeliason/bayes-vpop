import copy
import json
from pathlib import Path
import tempfile
import unittest

import jax.numpy as jnp
import numpy as np

from examples.validate_population import analytic_records
from validation.cases import reference_loglik
from validation.run import assess, manifest, tasks, verify_manifest, verify_record


def fixture():
    config = json.loads((Path(__file__).parents[1]/'validation/default.json').read_text())
    config.pop('grouped_counts', None)  # Legacy Gaussian fixture; grouped gates have their own check below.
    config.update(stress_dimensions=[1], stress_visits=[1, 12], stress_measurement_sd=[.5],
                  stress_eligibility_width=[.6], stress_bank_sizes=[8192], stress_scrambles=1)
    calibration = []
    for i in range(32):
        fit = dict(all_finite=True, split_rhat_max=1., standard_ess_min=600,
                   divergences=0, tree_depth_hits=0,
                   coverage={'0.5': [i % 2 == 0]*2, '0.9': [i < 29]*2})
        calibration.append(dict(replicate=i, fits={'analytic': copy.deepcopy(fit), 'integrated': copy.deepcopy(fit)},
                                agreement=dict(max_mean_shift_in_reference_sd=.01, max_relative_sd_change=.01)))
    stress = [dict(dimension=1, rows=[
        dict(dimension=1, case=0, max_log_ratio_error=.01, min_effective_candidates=100, benign=True, adequate=True),
        dict(dimension=1, case=1, max_log_ratio_error=20., min_effective_candidates=1., benign=False, adequate=False)])]
    return config, calibration, stress


class ValidationSuiteTests(unittest.TestCase):
    def test_grouped_count_reports_are_required_and_accuracy_is_gated(self):
        config, calibration, stress = fixture()
        config['grouped_counts'] = dict(modes=['shared', 'hierarchical'], concentrations=[20],
                                        totals=[50], bank_sizes=[8192], scrambles=1, gated_bank_size=8192)
        reports = [dict(mode=mode, rows=[dict(mode=mode, concentration=20, total=50,
                                             bank_size=8192, scramble=0, max_log_ratio_error=.01,
                                             min_effective_candidates=200)])
                   for mode in config['grouped_counts']['modes']]
        self.assertEqual(len(tasks(config)), 35)
        self.assertTrue(assess(calibration, stress, config, reports)['passed'])
        self.assertFalse(assess(calibration, stress, config, reports[:1])['passed'])
        reports[0]['rows'][0]['max_log_ratio_error'] = .2
        self.assertFalse(assess(calibration, stress, config, reports)['passed'])
        reports[0]['rows'][0]['max_log_ratio_error'] = .01
        reports[1]['rows'] = []
        self.assertFalse(assess(calibration, stress, config, reports)['passed'])

    def test_hard_stress_limits_remain_visible_without_failing_regression(self):
        config, calibration, stress = fixture()
        result = assess(calibration, stress, config)
        self.assertTrue(result['passed'], result['failures'])
        self.assertEqual(result['inadequate_stress_cases'], 1)

    def test_bad_mcmc_and_missing_replicates_fail(self):
        config, calibration, stress = fixture()
        calibration[0]['fits']['integrated']['split_rhat_max'] = float('nan')
        self.assertFalse(assess(calibration, stress, config)['passed'])
        self.assertFalse(assess(calibration[1:], stress, config)['passed'])

    def test_coverage_failure_is_not_hidden_by_analytic_agreement(self):
        config, calibration, stress = fixture()
        for report in calibration:
            report['fits']['integrated']['coverage']['0.9'] = [False, False]
        result = assess(calibration, stress, config)
        self.assertTrue(any('coverage' in f for f in result['failures']))

    def test_benign_accuracy_and_integration_disagreement_fail(self):
        config, calibration, stress = fixture()
        stress[0]['rows'][0]['max_log_ratio_error'] = .5
        self.assertFalse(assess(calibration, stress, config)['passed'])
        config, calibration, stress = fixture()
        calibration[0]['agreement']['max_mean_shift_in_reference_sd'] = .3
        self.assertFalse(assess(calibration, stress, config)['passed'])

    def test_tasks_and_manifest_detect_modified_source(self):
        config, _, _ = fixture()
        self.assertEqual(len(tasks(config)), 33)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'src').mkdir()
            (root/'src/example.py').write_text('x = 1\n')
            (root/'config.json').write_text(json.dumps(config))
            manifest(root, root/'config.json', root/'plan')
            record = json.loads((root/'plan/manifest.json').read_text())
            verify_manifest(record, root)
            changed = copy.deepcopy(record)
            changed['config']['gates']['max_rhat'] = 2.
            with self.assertRaisesRegex(ValueError, 'Manifest checksum mismatch'):
                verify_record(changed)
            (root/'src/example.py').write_text('x = 2\n')
            with self.assertRaisesRegex(ValueError, 'Staged source changed'):
                verify_manifest(record, root)

    def test_multidimensional_reference_reduces_to_existing_scalar_reference(self):
        y = np.array([[.1, .2, .4], [-.1, .3, .5]])
        z = np.array([.6, -.4])
        np.testing.assert_allclose(reference_loglik(y, z, .2, .6, 1),
                                   analytic_records(jnp.asarray(y), jnp.asarray(z), .2, .6), atol=1e-5)

    def test_repeated_coordinates_preserve_latent_linkage(self):
        y = np.array([[.1, .2, .4, -.1], [-.1, .3, .5, .2]])
        z = np.array([.6, -.4])
        from validation.cases import selected_multivariate
        from scipy.stats import multivariate_normal
        mu, v = selected_multivariate(z, .6, 2)
        covariance = v*np.ones((2, 2))+.2**2*np.eye(2)
        expected = sum(multivariate_normal.logpdf(y[:, [i, i+2]], np.repeat(mu[i], 2), covariance).sum()
                       for i in range(2))
        np.testing.assert_allclose(reference_loglik(y, z, .2, .6, 2), expected, atol=1e-10)


if __name__ == '__main__':
    unittest.main()
