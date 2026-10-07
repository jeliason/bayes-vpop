"""Prepare the public vascular IMC cohort and diagnose within-donor ROI variation.

No population fit is performed: treatment context and tissue sampling need to
support the intended inference, and the simple multinomial must pass its checks.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np


CD8 = 'CD8+ T Cells'
CD4 = 'CD4+ T Cells'
SOURCE_MD5 = '15ec99bbead85380c395319b32e99098'


def probabilities_from_states(states):
    """CD8/CD4 composition from native counts in the paper's PDAC state model.

    The common count unit cancels. CD4 includes helper, exhausted-helper, and
    regulatory cells; CD8 includes effector, exhausted, and progenitor-exhausted
    states. Predictions concern classified CD4/CD8 T cells only, assuming equal
    relative detection/capture. Invalid intensities yield NaN for rejection.
    """
    import jax.numpy as jnp
    cd8 = states['V_T.CD8'] + states['V_T.CD8_exh'] + states['V_T.CD8_pex']
    cd4 = states['V_T.Th'] + states['V_T.Th_exh'] + states['V_T.Treg']
    intensity = jnp.stack([cd8, cd4], axis=-1)
    total = intensity.sum(axis=-1, keepdims=True)
    valid = jnp.all(jnp.isfinite(intensity) & (intensity >= 0), axis=-1, keepdims=True) & (total > 0)
    return jnp.where(valid, intensity/jnp.where(total > 0, total, 1.), jnp.nan)


def probabilities_from_emulator(outputs):
    """Adapter for the paper's 38 natural-scale emulator outputs.

    Baseline channels: 2 = total CD8 section density, 19 = helper density
    multiplied by 0.875, 21 = Treg density. Undo 0.875 before adding Tregs.
    These mappings come from tools/observable_definitions.py and the calibration
    CSV in bayes-vpop-paper. All three use the same T-cell section correction.
    The observation-layer correspondence still needs application validation.
    """
    import jax.numpy as jnp
    outputs = jnp.asarray(outputs)
    if outputs.shape[-1] != 38:
        raise ValueError('Expected the paper emulator output vector of length 38')
    cd8, cd4 = outputs[..., 2], outputs[..., 19]/.875 + outputs[..., 21]
    intensity = jnp.stack([cd8, cd4], axis=-1)
    total = intensity.sum(axis=-1, keepdims=True)
    valid = jnp.all(jnp.isfinite(intensity) & (intensity >= 0), axis=-1, keepdims=True) & (total > 0)
    return jnp.where(valid, intensity/jnp.where(total > 0, total, 1.), jnp.nan)


def roi_homogeneity(counts, rng, simulations=1999):
    """Parametric check of one common CD8 probability across a donor's ROIs.

    ROI denominators are fixed; re-estimate the common probability in each
    replicate. A rejection can reflect spatial clustering, sampling, biology,
    or annotation differences, and does not identify a unique variance model.
    """
    counts = np.asarray(counts, dtype=int)
    counts = counts[counts.sum(axis=1) > 0]
    if len(counts) < 2 or counts.sum(axis=0).min() == 0:
        return {'informative': False}
    n = counts.sum(axis=1)
    p = counts[:, 0].sum()/n.sum()

    def statistic(success):
        probability = success.sum(axis=-1, keepdims=True)/n.sum()
        denominator = n*probability*(1-probability)
        return np.divide((success-n*probability)**2, denominator,
                         out=np.zeros_like(success, dtype=float), where=denominator > 0).sum(axis=-1)

    observed = float(statistic(counts[:, 0]))
    simulated = statistic(rng.binomial(n, p, size=(simulations, len(n))))
    return dict(informative=True, roi_count=len(n), pearson=observed,
                pearson_per_df=observed/(len(n)-1),
                bootstrap_p=(1+int(np.sum(simulated >= observed)))/(simulations+1),
                min_expected_count=float(np.min(n[:, None]*np.array([p, 1-p]))),
                cd8_fraction_min=float(np.min(counts[:, 0]/n)),
                cd8_fraction_max=float(np.max(counts[:, 0]/n)))


def prepare(metadata_path, raw_path, output):
    md5 = hashlib.file_digest(raw_path.open('rb'), 'md5').hexdigest()
    if md5 != SOURCE_MD5:
        raise ValueError('RDS checksum differs from the verified Zenodo release')
    counts = defaultdict(Counter)
    roi_long, donor_specimen = {}, {}
    ids = set()
    with metadata_path.open(newline='') as file:
        for row in csv.DictReader(file):
            cell, roi, long = row['cell_id'], row['ROIs_Short'], row['ROIs_Long']
            match = re.fullmatch(r'(P\d+)-R\d+', roi)
            specimen_match = re.search(r'PDAC_?(?:WD)?(\d+)_ROI_', long)
            if not match or not specimen_match:
                raise ValueError(f'Unrecognized donor/ROI identifier: {roi}, {long}')
            if cell in ids:
                raise ValueError(f'Duplicate cell ID: {cell}')
            ids.add(cell)
            donor, specimen = match[1], specimen_match[1]
            if roi in roi_long and roi_long[roi] != long:
                raise ValueError('A short ROI label maps to multiple source ROIs')
            if donor in donor_specimen and donor_specimen[donor] != specimen:
                raise ValueError('A donor maps to multiple specimens')
            roi_long[roi], donor_specimen[donor] = long, specimen
            counts[roi][row['Cell_Types'].strip()] += 1
    if len(set(donor_specimen.values())) != len(donor_specimen):
        raise ValueError('A specimen maps to multiple donors')
    rois = sorted(counts, key=lambda r: list(map(int, re.findall(r'\d+', r))))
    donors = sorted(donor_specimen, key=lambda d: int(d[1:]))
    labels = sorted(set().union(*(set(c) for c in counts.values())))
    if not {CD8, CD4}.issubset(labels):
        raise ValueError('Required CD4/CD8 annotations are absent')
    output.mkdir(parents=True, exist_ok=False)
    roi_matrix = np.array([[counts[r][CD8], counts[r][CD4]] for r in rois])
    donor_index = np.array([donors.index(r.split('-')[0]) for r in rois])
    donor_matrix = np.stack([roi_matrix[donor_index == i].sum(axis=0) for i in range(len(donors))])
    np.savez(output/'counts.npz', donor_ids=donors, roi_ids=rois,
             donor_index=donor_index, roi_counts=roi_matrix, donor_counts=donor_matrix,
             categories=[CD8, CD4])
    rows = [dict(donor_id=r.split('-')[0], specimen_id=donor_specimen[r.split('-')[0]],
                 roi_id=r, source_roi=roi_long[r], total_segmented_cells=sum(counts[r].values()),
                 cell_type_counts={k: counts[r][k] for k in labels}) for r in rois]
    (output/'roi_counts.json').write_text(json.dumps(rows, indent=2)+'\n')
    rng = np.random.default_rng(20260916)
    diagnostics = {d: roi_homogeneity(roi_matrix[donor_index == i], rng) for i, d in enumerate(donors)}
    informative = sum(r['informative'] for r in diagnostics.values())
    threshold = .05/informative if informative else None
    rejected = [d for d, r in diagnostics.items() if r['informative'] and r['bootstrap_p'] <= threshold]
    report = dict(source='https://zenodo.org/records/10246315', rds_md5=md5,
                  metadata_sha256=hashlib.file_digest(metadata_path.open('rb'), 'sha256').hexdigest(),
                  donors=len(donors), analyzed_rois=len(rois), cells=len(ids),
                  categories=labels, selected_cells=int(donor_matrix.sum()),
                  excluded_cells=int(len(ids)-donor_matrix.sum()),
                  roi_counts_by_donor={d: int(np.sum(donor_index == i)) for i, d in enumerate(donors)},
                  diagnostic_seed=20260916, bootstrap_simulations=1999,
                  homogeneity_diagnostics=diagnostics, bonferroni_threshold=threshold,
                  donors_rejecting_common_roi_probability=rejected,
                  treatment_context='Not present in the inspected cell metadata; untreated status not established.',
                  eligibility='Surgically resected specimens with selected ROIs; no fitted enrollment rule.',
                  model_status='Observation adapter prepared; mechanistic inference not run.')
    (output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    lines = ['# Vascular IMC: first observation application', '',
             f"Verified source MD5 `{md5}`. {len(ids):,} cells, {len(donors)} donors, {len(rois)} analyzed ROIs. "
             'The cell object has 34 ROIs; the raw-image archive audit counted 35. '
             'P4 has three annotated ROIs (source ROI 02–04), so source ROI 01 is absent from this object. '
             'The reason for its absence is not established here.', '',
             'The first endpoint is CD8 among classified CD4/CD8 T cells. Denominators exclude other labels '
             '(including artifacts); they are conditional T-cell denominators, not total tissue cellularity.', '',
             '| Donor | ROIs | CD8 | CD4 | CD8 fraction | ROI Pearson / df | Bootstrap p |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for i, d in enumerate(donors):
        c = donor_matrix[i]
        r = diagnostics[d]
        lines.append(f"| {d} | {np.sum(donor_index == i)} | {c[0]} | {c[1]} | {c[0]/c.sum():.3f} | "
                     f"{r.get('pearson_per_df', float('nan')):.1f} | {r.get('bootstrap_p', float('nan')):.4f} |")
    lines += ['', f"{len(rejected)}/{informative} donors reject a common within-donor ROI probability at a "
              f"Bonferroni threshold of {threshold:.5f} (1,999 parametric replicates). "
              'This checks the homogeneous multinomial observation model; rejection does not identify the cause.', '',
              'Pooling ROI counts into one donor vector assumes a common probability and does not remove spatial '
              'overdispersion. Donor vectors are supplied for inspection; they are not automatically approved as '
              'multinomial calibration inputs. A tissue-region model or a justified sampling-uncertainty model is needed '
              'if the homogeneous model fails.', '',
              '## Simulator connection', '',
              '`probabilities_from_states` uses total CD8 and total CD4, including exhausted and regulatory states. '
              '`probabilities_from_emulator` uses baseline CD8 density (channel 2), helper density (channel 19, '
              'divided by its existing 0.875 factor), and Treg density (channel 21). '
              'The shared section-density correction cancels in the ratio. '
              'This assumes comparable capture/classification of CD4 and CD8 T cells.', '',
              'Clinical treatment status and population-selection weights are not supplied by this cell object. '
              'No untreated-population fit has been run. ROI area fields describe segmented cells and must not '
              'be used as sampled tissue areas. Donors are the independent population units; cells and ROIs are linked observations.', '']
    (output/'SUMMARY.md').write_text('\n'.join(lines))
    print(json.dumps({k: report[k] for k in ['donors', 'analyzed_rois', 'cells', 'selected_cells',
                                           'donors_rejecting_common_roi_probability']}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata', type=Path, required=True)
    parser.add_argument('--rds', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.metadata, args.rds, args.output)
