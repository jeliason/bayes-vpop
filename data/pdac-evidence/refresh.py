"""Refresh evidence summaries and their observable/scenario reference catalogs."""
from __future__ import annotations
import argparse
import ast
import copy
import csv
import io
import json
import math
import sys
from pathlib import Path
import yaml

TABLE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TABLE_DIR.parents[1] / 'src'))
from bayes_vpop.evidence import validate_observables

FIELDS = 'evidence_id observable_id statistic value status n_patients cohort_id scenario_id patient_id roi_id timepoint source'.split()
OBS_FIELDS = 'observable_id label units operation operands model_formula model_mapping_status implementation constants notes'.split()
SCENARIO_FIELDS = 'scenario_id campaign_alias start_day stop_day protocol_file'.split()


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def render(rows, fields=FIELDS):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def formula(code):
    """Inline straight-line locals without changing NumPy guards or units."""
    fn = ast.parse(code).body[0]
    bindings = {}
    class Inline(ast.NodeTransformer):
        def visit_Name(self, node):
            return copy.deepcopy(bindings.get(node.id, node))
    for statement in fn.body:
        if isinstance(statement, (ast.Import, ast.ImportFrom, ast.Expr)):
            continue
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name):
            bindings[statement.targets[0].id] = Inline().visit(copy.deepcopy(statement.value))
        elif isinstance(statement, ast.Return):
            return ast.unparse(Inline().visit(copy.deepcopy(statement.value)))
        else:
            raise ValueError('Non-straight-line observable needs an explicit trajectory mapping')
    raise ValueError('Observable has no return')


def canonical(root):
    sys.path.insert(0, str(root))
    from campaign.config import load_config
    from campaign.stages.corpus import _documents, build
    cfg = load_config(root / 'campaign/campaign.yaml')
    corpus, _, _ = build(cfg)
    docs = {d.get('calibration_target_id', p.stem): (p, d)
            for p, d in _documents(cfg.inputs['targets_dir'])}
    cohorts = corpus.cohorts.as_dict()
    rows, observables = [], []
    for target in sorted(corpus.targets, key=lambda t: t.target_id):
        path, doc = docs[target.target_id]
        obs = doc['observable']
        growth = target.target_id == 'tumor_diameter_growth'
        observables.append(dict(
            observable_id=target.target_id, label=target.target_id, units=target.units,
            operation='', operands='',
            model_formula=('365 * (D(t1) - D(t0)) / (t1 - t0); D(t) = 2 * cbrt(3 * V_T(t) / (4 * pi))'
                     if growth else formula(obs['code'])),
            model_mapping_status='implemented',
            implementation=('pdac-paper/reduce/reduce_species.py:tumor_diameter_growth' if growth
                            else 'pdac-paper/' + path.relative_to(root).as_posix() + '#observable.code'),
            constants=json.dumps({x['name']: {'value': x['value'], 'units': x.get('units', '')}
                                  for x in obs.get('constants', [])}, sort_keys=True),
            notes=('Use first/last available samples through GROWTH_DAYS + TIME_TOL_DAYS, currently day 90.51; V_T in mL=cm3 and time in days. Invalid/nonpositive volumes or insufficient samples produce NaN. The reducer is authoritative for this precomposed readout.'
                   if growth else obs.get('mapping_rationale', ''))))
    for r in corpus.rows:
        path, doc = docs[r.target_id]
        scenarios = cohorts[r.cohort_id].scenarios
        if len(scenarios) != 1:
            raise ValueError(f'{r.target_id}: explicitly resolve multiple scenarios')
        obs = doc['observable']
        rows.append(dict(evidence_id='summary/' + r.label, observable_id=r.target_id,
                         statistic=f'q{r.p:g}' if r.p is not None else r.stat.value,
                         value=str(r.value), status='canonical', n_patients=str(r.n),
                         cohort_id=r.cohort_id, scenario_id=cfg.mechanism['arms'][scenarios[0]],
                         patient_id='', roi_id='',
                         timepoint=('pre-day-90 interval' if r.target_id == 'tumor_diameter_growth'
                                    else f"{obs.get('readout_time', '')} {obs.get('readout_time_unit', '')}".strip()),
                         source='pdac-paper/' + path.relative_to(root).as_posix()))
    return rows, observables


def scenarios(root, model_root):
    sys.path.insert(0, str(root))
    from campaign.config import load_config
    cfg = load_config(root / 'campaign/campaign.yaml')
    aliases = {v: k for k, v in cfg.mechanism['arms'].items()}
    rows = []
    for path in sorted((model_root / 'scenarios').glob('*.yaml')):
        doc = yaml.safe_load(path.read_text())
        sim = doc['sim_config']
        if sim['time_units'] != 'day':
            raise ValueError(f'{path}: convert protocol units explicitly')
        rows.append(dict(scenario_id=doc['scenario_id'], campaign_alias=aliases.get(doc['scenario_id'], ''),
                         start_day=str(sim['start_time']), stop_day=str(sim['stop_time']),
                         protocol_file='qspio-pdac/scenarios/' + path.name))
    if not set(aliases) <= {r['scenario_id'] for r in rows}:
        raise ValueError('Campaign scenarios are missing from the model checkout')
    return rows


def unique(rows, key):
    values = [r[key] for r in rows]
    if any(not x for x in values) or len(set(values)) != len(values):
        raise ValueError(f'Missing or duplicate {key}')
    return set(values)


def validate(rows, observables, protocols):
    unique(rows, 'evidence_id')
    obs_ids = unique(observables, 'observable_id')
    validate_observables(observables)
    scenario_ids = unique(protocols, 'scenario_id')
    for r in rows:
        if set(r) != set(FIELDS) or None in r.values():
            raise ValueError('Unexpected columns or malformed evidence row')
        eid = r['evidence_id']
        if r['observable_id'] not in obs_ids:
            raise ValueError(f'{eid}: unknown observable')
        if r['scenario_id'] and r['scenario_id'] not in scenario_ids:
            raise ValueError(f'{eid}: unknown scenario')
        if r['status'] not in {'canonical', 'collected', 'pending_extraction', 'not_reported', 'not_applicable'}:
            raise ValueError(f'{eid}: invalid status')
        if (r['status'] in {'canonical', 'collected'}) != bool(r['value']):
            raise ValueError(f'{eid}: value/status mismatch')
        if (r['status'] == 'canonical') != eid.startswith('summary/'):
            raise ValueError(f'{eid}: canonical rows must come from the corpus')
        if not r['source']:
            raise ValueError(f'{eid}: missing source')
        if r['n_patients'] and (not r['n_patients'].isdigit() or int(r['n_patients']) < 1):
            raise ValueError(f'{eid}: invalid n_patients')
        if r['value'] and not math.isfinite(float(r['value'])):
            raise ValueError(f'{eid}: nonfinite value')
        if r['statistic'] == 'count' and r['value']:
            value = float(r['value'])
            if value < 0 or not value.is_integer() or not r['patient_id'] or not r['roi_id']:
                raise ValueError(f'{eid}: invalid linked count')
    for o in observables:
        if set(o) != set(OBS_FIELDS) or None in o.values():
            raise ValueError('Unexpected columns or malformed observable row')
        if o['model_mapping_status'] not in {'implemented', 'needs_mapping', 'proposed'}:
            raise ValueError('Unknown mapping status')
        if o['model_mapping_status'] == 'implemented' and (not o['model_formula'] or not o['implementation']):
            raise ValueError('Implemented observable lacks formula or source')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--pdac-root', type=Path, required=True)
    parser.add_argument('--model-root', type=Path)
    args = parser.parse_args()
    existing = read_csv(TABLE_DIR / 'evidence.csv')
    previous_obs = read_csv(TABLE_DIR / 'observables.csv')
    rows, obs = canonical(args.pdac_root.resolve())
    previous_by_id = {r['observable_id']: r for r in previous_obs}
    for row in obs:
        previous = previous_by_id.get(row['observable_id'], {})
        for field in ('operation', 'operands'):
            row[field] = previous.get(field, '')
    ids = {r['observable_id'] for r in obs}
    obs += [r for r in previous_obs if r['observable_id'] not in ids]
    rows += [r for r in existing if not r['evidence_id'].startswith('summary/')]
    protocols = scenarios(args.pdac_root.resolve(), args.model_root or args.pdac_root.resolve().parent / 'qspio-pdac')
    validate(rows, obs, protocols)
    for filename, data, fields in [('evidence.csv', rows, FIELDS), ('observables.csv', obs, OBS_FIELDS), ('scenarios.csv', protocols, SCENARIO_FIELDS)]:
        path = TABLE_DIR / filename
        text = render(data, fields)
        if args.check:
            if path.read_text() != text:
                raise SystemExit(f'{filename} is stale; refresh and review the diff')
        else:
            path.write_text(text)
    print(f'{len(rows)} evidence rows, {len(obs)} observables, {len(protocols)} model scenarios')


if __name__ == '__main__':
    main()
