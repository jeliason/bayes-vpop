"""Table derivations preserve measurement context and source linkage."""

import copy
import unittest

from bayes_vpop.evidence import derive_observable, validate_observables


def catalog():
    return [dict(observable_id=x, operation='', operands='') for x in ('a', 'b', 'area')] + [
        dict(observable_id='total', operation='sum', operands='["a", "b"]'),
        dict(observable_id='fraction', operation='ratio', operands='["a", "total"]'),
        dict(observable_id='density', operation='ratio', operands='["a", "area"]'),
    ]


def measurement(oid, value, **context):
    return dict(evidence_id=oid, observable_id=oid, value=value,
                cohort='study', patient='P1', roi='R1', scenario='', time='resection') | context


KEYS = ('cohort', 'patient', 'roi', 'scenario', 'time')


class EvidenceTests(unittest.TestCase):
    def test_nested_ratio_keeps_components_and_unique_source_ids(self):
        rows = [measurement('a', '12'), measurement('b', '18')]
        original = copy.deepcopy(rows)
        result, = derive_observable(rows, catalog(), 'fraction', sample_keys=KEYS)
        self.assertEqual((result['numerator'], result['denominator'], result['value']), (12, 30, .4))
        self.assertEqual(result['evidence_ids'], ('a', 'b'))
        self.assertEqual(rows, original)
        # The same source values also support an exposure denominator.
        density, = derive_observable(rows + [measurement('area', '.5')], catalog(), 'density', sample_keys=KEYS)
        self.assertEqual(density['value'], 24.)
        total, = derive_observable(rows, catalog(), 'total', sample_keys=KEYS)
        self.assertEqual(total['value'], 30)

    def test_context_keys_never_cross_match(self):
        for key in KEYS:
            with self.subTest(key=key):
                rows = [measurement('a', 12), measurement('b', 18, **{key: 'different'})]
                result = derive_observable(rows, catalog(), 'fraction', sample_keys=KEYS)
                self.assertEqual(len(result), 2)
                self.assertTrue(all(r['value'] is None for r in result))
                self.assertTrue(all(r['denominator'] is None for r in result))

    def test_missing_components_and_measured_zeros_are_distinct(self):
        for missing in ('', None):
            result, = derive_observable([measurement('a', 0), measurement('b', missing)],
                                       catalog(), 'fraction', sample_keys=KEYS)
            self.assertEqual(result['numerator'], 0)
            self.assertIsNone(result['denominator'])
            self.assertIsNone(result['value'])
            self.assertEqual(result['evidence_ids'], ('a', 'b'))
        result, = derive_observable([measurement('a', 0), measurement('b', 0)],
                                   catalog(), 'fraction', sample_keys=KEYS)
        self.assertEqual((result['numerator'], result['denominator']), (0, 0))
        self.assertIsNone(result['value'])
        result, = derive_observable([measurement('a', 0), measurement('b', 2)],
                                   catalog(), 'fraction', sample_keys=KEYS)
        self.assertEqual(result['value'], 0)
        self.assertEqual(derive_observable([], catalog(), 'fraction', sample_keys=KEYS), [])

    def test_ambiguous_measurements_and_bad_values_fail(self):
        bad_rows = [
            [measurement('a', 1), measurement('a', 2, evidence_id='replicate')],
            [measurement('a', 1), measurement('b', 2, evidence_id='a')],
            [measurement('a', 'nan')], [measurement('a', 'inf')],
            [measurement('a', 'not a number')], [measurement('a', 1, evidence_id='')],
            [measurement('a', '1e308'), measurement('b', '1e308')],
        ]
        for rows in bad_rows:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                derive_observable(rows, catalog(), 'fraction', sample_keys=KEYS)
        row = measurement('a', 1)
        del row['roi']
        with self.assertRaises(KeyError):
            derive_observable([row], catalog(), 'fraction', sample_keys=KEYS)

    def test_invalid_catalog_definitions_fail_before_reading_data(self):
        for operation, operands in [('multiply', '["a", "b"]'), ('sum', '["a"]'),
                                    ('ratio', '["a", "b", "area"]'), ('', '["a"]'),
                                    ('sum', '["a", "a"]'), ('ratio', '["a", "unknown"]'),
                                    ('sum', '{}'), ('sum', '[1, 2]'), ('sum', 'broken json')]:
            definitions = catalog()
            definitions[-1].update(operation=operation, operands=operands)
            with self.subTest(operation=operation, operands=operands), self.assertRaises(ValueError):
                derive_observable([], definitions, 'fraction', sample_keys=KEYS)
        for operands in ('["fraction", "a"]', '["total", "a"]'):
            definitions = catalog()
            definitions[3]['operands'] = operands
            with self.assertRaises(ValueError):
                validate_observables(definitions)
        with self.assertRaises(ValueError):
            validate_observables(catalog() + [catalog()[0]])

    def test_unknown_target_and_invalid_grouping_fail(self):
        with self.assertRaises(ValueError):
            derive_observable([], catalog(), 'unknown', sample_keys=KEYS)
        for keys in ((), ('patient', 'patient'), ('value',), 'patient'):
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                derive_observable([], catalog(), 'fraction', sample_keys=keys)


if __name__ == '__main__':
    unittest.main()
