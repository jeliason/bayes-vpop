"""Connect PDAC evidence tables to grouped count inference.

Run a wiring check: PYTHONPATH=src python -m examples.pdac_counts
This evaluates illustrative probabilities, not a calibrated mechanistic fit.
Treatment, selection and equal CD4/CD8 capture remain application assumptions.
"""

import argparse
import csv
from pathlib import Path

import jax
import numpy as np

from bayes_vpop.evidence import derive_observable, group_measurements
from bayes_vpop.integration import population_log_likelihood
from bayes_vpop.observations import (
    grouped_beta_binomial_patient_log_likelihood, validate_binomial_counts,
)
from examples.grouped_counts import make_count_model
from examples.vascular_imc import probabilities_from_states


EVIDENCE_DIR = Path(__file__).resolve().parents[1] / 'data/pdac-evidence'
GROUP_KEYS = ('cohort_id', 'patient_id')
MEASUREMENT_KEYS = ('roi_id', 'scenario_id', 'timepoint')


def load_counts(directory=EVIDENCE_DIR):
    """Return ordinary arrays plus row/group linkage from the existing tables.

    Only collected individual vascular-IMC counts are selected. This is an
    explicit endpoint selection, not a declaration of calibration eligibility.
    A complete zero-trial ROI remains observed; missing components are masked.
    """
    directory = Path(directory)
    with (directory / 'evidence.csv').open(newline='') as file:
        evidence = [r for r in csv.DictReader(file)
                    if r['cohort_id'] == 'vascular_imc'
                    and r['statistic'] == 'count' and r['status'] == 'collected']
    with (directory / 'observables.csv').open(newline='') as file:
        observables = list(csv.DictReader(file))
    rows = derive_observable(evidence, observables, 'imc_cd8_given_tcells',
                             sample_keys=GROUP_KEYS + MEASUREMENT_KEYS)
    if len({(r['scenario_id'], r['timepoint']) for r in rows}) > 1:
        raise ValueError('This example requires one scenario/time context for its probability mapping')
    arrays, groups, row_indices = group_measurements(
        rows, group_keys=GROUP_KEYS, measurement_keys=MEASUREMENT_KEYS,
        value_columns=('numerator', 'denominator'))
    counts, totals = arrays['numerator'], arrays['denominator']
    observed = np.isfinite(counts) & np.isfinite(totals)
    validate_binomial_counts(counts, totals, observed)
    return dict(counts=counts, totals=totals, observed=observed,
                groups=groups, row_indices=row_indices, rows=rows)


def make_imc_model(data, predict_states, dimension, mode='shared', **prior_options):
    """Connect caller-supplied PDAC state predictions to a NumPyro model.

    predict_states(z_mu, z_w) supplies native cell counts for a fixed population
    bank, shaped (V,) or (P, V). Its treatment/time mapping and population prior
    transform belong to the application. For (P, V), follow data['groups'] order.
    The CD4/CD8 state mapping is explicit Python, not an evaluated table formula.
    Both shared and partially pooled donor concentrations are supported.
    """
    def predict(z_mu, z_w):
        return probabilities_from_states(predict_states(z_mu, z_w))[..., 0]

    return make_count_model(data['counts'], data['totals'], predict, dimension,
                            mode, observed=data['observed'], **prior_options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence-dir', type=Path, default=EVIDENCE_DIR)
    args = parser.parse_args()
    jax.config.update('jax_enable_x64', True)
    data = load_counts(args.evidence_dir)
    conditional = grouped_beta_binomial_patient_log_likelihood(
        data['counts'], data['totals'], np.array([.25, .5, .75]), 20., data['observed'])
    print(f"{len(data['groups'])} donors, {data['observed'].sum()} observed ROIs; "
          f"arrays {data['counts'].shape}; {int(np.nansum(data['totals']))} CD4/CD8 cells")
    print('Illustrative population log likelihood:', float(population_log_likelihood(conditional)))
    print('Wiring check only; no mechanistic fit or scenario assignment performed.')


if __name__ == '__main__':
    main()
