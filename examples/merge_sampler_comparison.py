"""Merge separately executed bank/sampler fits into one comparison report."""

import argparse
import json
from pathlib import Path

import numpy as np

from compare_mixed_samplers import update_comparisons, write_report


def merge(root):
    names = ['base_nuts', 'base_aies', 'independent_nuts', 'independent_aies']
    reports = [json.loads((root / name / 'report.json').read_text()) for name in names]
    ignored = {'output', 'comparison_bank', 'comparison_sampler'}
    settings = lambda r: {k: v for k, v in r['settings'].items() if k not in ignored}
    reference = reports[0]
    with np.load(root / names[0] / 'observations.npz') as data:
        observations = {key: data[key] for key in data.files}
    for name, report in zip(names, reports):
        if settings(report) != settings(reference):
            raise ValueError(f'Incompatible inference settings: {name}')
        for key in ['provenance_sha256', 'numpyro_source', 'numpyro_version', 'jax_version', 'precision']:
            if report[key] != reference[key]:
                raise ValueError(f'Incompatible {key}: {name}')
        with np.load(root / name / 'observations.npz') as data:
            if set(data.files) != set(observations):
                raise ValueError(f'Incompatible observation fields: {name}')
            for key, value in observations.items():
                np.testing.assert_array_equal(data[key], value)
    combined = dict(reference)
    combined['settings'] = settings(reference)
    combined['settings']['output'] = str(root)
    combined['fits'] = {name: report['fits'][name] for name, report in zip(names, reports)}
    combined['execution'] = 'Separate Slurm array tasks; runtimes are per-fit compute time, not array elapsed time. Shared-node contention can affect timing.'
    update_comparisons(combined)
    write_report(combined, root)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    merge(parser.parse_args().root)
