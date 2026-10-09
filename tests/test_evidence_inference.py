"""Table-to-inference checks against source counts and independent densities."""
import json
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from numpyro.infer.util import log_density
from scipy.special import expit, logsumexp
from scipy.stats import betabinom

from bayes_vpop.evidence import group_measurements
from examples.pdac_counts import EVIDENCE_DIR, load_counts, make_imc_model


class GroupMeasurementsTests(unittest.TestCase):
    def test_ragged_missing_and_zero_measurements_keep_linkage(self):
        rows = [dict(cohort='A', patient='1', roi='a', y=0, n=0),
                dict(cohort='B', patient='1', roi='a', y=2, n=4),
                dict(cohort='A', patient='1', roi='b', y=1, n=None)]
        arrays, groups, indices = group_measurements(
            rows, group_keys=('cohort', 'patient'), measurement_keys=('roi',),
            value_columns=('y', 'n'))
        self.assertEqual(groups, (('A', '1'), ('B', '1')))
        np.testing.assert_array_equal(indices, [[0, 2], [1, -1]])
        np.testing.assert_allclose(arrays['y'], [[0, 1], [2, np.nan]], equal_nan=True)
        np.testing.assert_array_equal(np.isfinite(arrays['y']) & np.isfinite(arrays['n']),
                                      [[True, False], [True, False]])

    def test_ambiguous_or_invalid_input_fails(self):
        row = dict(patient='1', roi='a', value=1)
        for rows in ([], [row, row], [row | {'patient': ''}], [row | {'value': np.nan}],
                     [row | {'value': np.inf}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                group_measurements(rows, group_keys=('patient',),
                                   measurement_keys=('roi',), value_columns=('value',))


class EvidenceInferenceTests(unittest.TestCase):
    def setUp(self):
        self.precision = jax.config.x64_enabled
        jax.config.update('jax_enable_x64', True)

    def tearDown(self):
        jax.config.update('jax_enable_x64', self.precision)

    def test_tables_match_raw_counts_without_pooling_or_geometry(self):
        data = load_counts()
        raw = json.loads((EVIDENCE_DIR / 'extracted/vascular-imc/roi_counts.json').read_text())
        source = {r['roi_id']: r for r in raw}
        self.assertEqual(data['counts'].shape, (9, 4))
        self.assertEqual(int(data['observed'].sum()), 34)
        self.assertEqual(int(np.nansum(data['totals'])), 17166)
        for p, group in enumerate(data['groups']):
            for r, i in enumerate(data['row_indices'][p]):
                if i < 0:
                    self.assertFalse(data['observed'][p, r])
                    continue
                row = data['rows'][i]
                original = source[row['roi_id']]
                self.assertEqual(group, ('vascular_imc', original['donor_id']))
                self.assertEqual(row['scenario_id'], '')
                c = original['cell_type_counts']
                self.assertEqual(data['counts'][p, r], c['CD8+ T Cells'])
                self.assertEqual(data['totals'][p, r], c['CD8+ T Cells'] + c['CD4+ T Cells'])
                self.assertEqual(len(row['evidence_ids']), 2)

    def test_numpyro_connection_groups_before_integrating_and_differentiates(self):
        data = load_counts()
        bank = jnp.array([-1., -.2, .4, 1.2])

        def states(z_mu, z_w):
            cd8 = jnp.exp(z_mu[0] + jnp.exp(.2*z_w[0])*bank)
            return {'V_T.CD8': cd8*.6, 'V_T.CD8_exh': cd8*.3, 'V_T.CD8_pex': cd8*.1,
                    'V_T.Th': jnp.ones(4)*.5, 'V_T.Th_exh': jnp.ones(4)*.2,
                    'V_T.Treg': jnp.ones(4)*.3}

        params = dict(z_mu=jnp.array([.2]), z_w=jnp.array([-.3]), log_kappa_mean=jnp.log(15.))
        p = expit(.2 + np.exp(-.06)*np.asarray(bank))
        for mode in ('shared', 'hierarchical'):
            values = dict(params)
            kappa = np.full(9, 15.)
            if mode == 'hierarchical':
                offsets = np.linspace(-1., 1., 9)
                values.update(log_kappa_sd=.4, kappa_offset=jnp.asarray(offsets))
                kappa *= np.exp(.4*offsets)
            model = make_imc_model(data, states, 1, mode)
            density, trace = log_density(model, (), {}, values)
            expected = 0.
            for donor, k in enumerate(kappa):
                keep = data['observed'][donor]
                y, n = data['counts'][donor, keep], data['totals'][donor, keep]
                expected += logsumexp([betabinom.logpmf(y, n, k*q, k*(1-q)).sum() for q in p])-np.log(4)
            actual = trace['likelihood']['fn'].log_prob(trace['likelihood']['value'])
            self.assertAlmostEqual(float(actual), expected, places=8)
            self.assertTrue(np.isfinite(density))
            gradient = jax.jit(jax.grad(lambda mu: log_density(
                model, (), {}, values | {'z_mu': mu})[0]))(values['z_mu'])
            self.assertTrue(np.isfinite(gradient).all())


if __name__ == '__main__':
    unittest.main()
