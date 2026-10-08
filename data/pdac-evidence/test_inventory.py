"""Checks for evidence/catalog joins and faithful source-formula transcription."""
from pathlib import Path
import os
import json
import warnings
import numpy as np
import pytest
import yaml
from refresh import canonical, read_csv, scenarios, validate
from bayes_vpop.evidence import derive_observable

TABLE_DIR = Path(__file__).resolve().parent
ROOT = Path(os.environ['PDAC_PAPER_ROOT'])


def tables():
    return tuple(read_csv(TABLE_DIR / f'{name}.csv')
                 for name in ('evidence', 'observables', 'scenarios'))


def test_evidence_catalog_joins_and_canonical_values():
    rows, obs, protocols = tables()
    validate(rows, obs, protocols)
    expected, _ = canonical(ROOT)
    assert [r for r in rows if r['status'] == 'canonical'] == expected
    assert len(expected) == 93


@pytest.mark.parametrize('column,value', [('scenario_id','invented_protocol'),
                                         ('observable_id','invented_observable'),
                                         ('value','')])
def test_bad_joins_and_blank_collected_values_fail(column, value):
    rows, obs, protocols = tables()
    rows[0][column] = value
    with pytest.raises(ValueError):
        validate(rows, obs, protocols)


def test_compact_imc_rows_preserve_source_counts_and_linkage():
    rows, observables, _ = tables()
    raw = json.loads((TABLE_DIR / 'extracted/vascular-imc/roi_counts.json').read_text())
    counts = [r for r in rows if r['evidence_id'].startswith('imc/')]
    obs = {r['observable_id']: r for r in read_csv(TABLE_DIR / 'observables.csv')}
    derived = derive_observable(
        rows, observables, 'imc_total_segmented_cells',
        sample_keys=('cohort_id', 'patient_id', 'roi_id', 'scenario_id', 'timepoint'))
    totals = {r['roi_id']: r for r in derived}
    assert len(totals) == len(raw) == 34
    assert all('denominator' not in row for row in rows)
    for roi in raw:
        selected = [r for r in counts if r['roi_id'] == roi['roi_id']]
        assert {obs[r['observable_id']]['label']:int(r['value']) for r in selected} == roi['cell_type_counts']
        assert {r['patient_id'] for r in selected} == {roi['donor_id']}
        assert totals[roi['roi_id']]['value'] == roi['total_segmented_cells']
        assert set(totals[roi['roi_id']]['evidence_ids']) == {r['evidence_id'] for r in selected}
        assert all(not r['scenario_id'] for r in selected)


def test_derived_cd8_fraction_matches_original_roi_counts():
    rows, obs, _ = tables()
    keys = ('cohort_id', 'patient_id', 'roi_id', 'scenario_id', 'timepoint')
    raw = json.loads((TABLE_DIR / 'extracted/vascular-imc/roi_counts.json').read_text())
    source = {r['roi_id']: r for r in raw}
    assert 'imc_cd4_given_tcells' not in {r['observable_id'] for r in obs}
    endpoint, category = 'imc_cd8_given_tcells', 'CD8+ T Cells'
    derived = derive_observable(rows, obs, endpoint, sample_keys=keys)
    assert len(derived) == len(source) == 34
    assert len({r['patient_id'] for r in derived}) == 9
    for row in derived:
        counts = source[row['roi_id']]['cell_type_counts']
        total = counts['CD4+ T Cells'] + counts['CD8+ T Cells']
        assert row['numerator'] == counts[category]
        assert row['denominator'] == total
        assert row['value'] == (counts[category] / total if total else None)
        assert len(row['evidence_ids']) == 2
        assert row['scenario_id'] == ''  # No invented treatment context.


def test_formula_catalog_matches_source_implementations():
    _, obs, _ = tables()
    tested = 0
    for row in obs:
        if row['model_mapping_status'] != 'implemented' or not row['implementation'].endswith('#observable.code'):
            continue
        doc = yaml.safe_load((ROOT / row['implementation'].split('#')[0].removeprefix('pdac-paper/')).read_text())
        source = doc['observable']
        constants = {c['name']: c['value'] for c in source.get('constants', [])}
        # Multiple positive values plus a zero vector exercise ratio guards too.
        species = {key: np.array([1., 2., 5., 0.]) for key in source['species']}
        scope = {}
        exec(source['code'], scope)
        with warnings.catch_warnings(), np.errstate(all='ignore'):
            warnings.simplefilter('ignore')
            expected = scope['compute_observable'](0., species, constants)
            result = eval(row['model_formula'], {'np': np, 'species_dict': species, 'constants': constants})
        np.testing.assert_allclose(result, expected, equal_nan=True)
        tested += 1
    assert tested == 36  # The remaining mapping is the trajectory-based reducer.
