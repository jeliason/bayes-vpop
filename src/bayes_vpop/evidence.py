"""Resolve table-defined evidence derivations before constructing inference arrays."""

import json
import math


def _definitions(observables):
    definitions = {}
    for row in observables:
        oid = row['observable_id']
        if not oid or oid in definitions:
            raise ValueError(f'Missing or duplicate observable ID: {oid!r}')
        operation = row.get('operation', '')
        operands = json.loads(row.get('operands') or '[]')
        if (not isinstance(operands, list)
                or any(not isinstance(x, str) or not x for x in operands)):
            raise ValueError(f'{oid}: operands must be a JSON list of observable IDs')
        if (operation not in {'', 'sum', 'ratio'}
                or (not operation and operands)
                or (operation == 'sum' and len(operands) < 2)
                or (operation == 'ratio' and len(operands) != 2)):
            raise ValueError(f'{oid}: invalid operation or operand count')
        if operation == 'sum' and len(set(operands)) != len(operands):
            raise ValueError(f'{oid}: repeated sum operand')
        definitions[oid] = (operation, operands)

    visited, active = set(), set()

    def visit(oid):
        if oid not in definitions:
            raise ValueError(f'Unknown operand: {oid}')
        if oid in active:
            raise ValueError(f'Cyclic observable definition: {oid}')
        if oid not in visited:
            active.add(oid)
            for operand in definitions[oid][1]:
                visit(operand)
            active.remove(oid)
            visited.add(oid)

    for oid in definitions:
        visit(oid)
    return definitions


def validate_observables(observables):
    """Check IDs, operations, JSON operands, references and cycles; return None."""
    _definitions(observables)


def derive_observable(evidence, observables, observable_id, *, sample_keys):
    """Return derived rows from individual measurements in the same sample.

    Inputs are iterable row dictionaries, e.g. from csv.DictReader. The catalog
    has observable_id, operation (blank, sum or ratio), and operands (a JSON list
    of IDs). Model formulas are never executed. Select individual measurements
    before calling; applying operations to cohort summaries is not supported.

    sample_keys explicitly names the columns defining a measurement context,
    including study, patient, sample, scenario and time as applicable. Each leaf
    observable must have at most one row per context; duplicates fail rather
    than being pooled. Only contexts with at least one relevant leaf are emitted.
    Missing key columns fail; blank key values match literally, not as wildcards.

    Results retain those keys, observable_id, value and contributing evidence_ids.
    Ratios also retain numerator and denominator, for count or exposure likelihoods.
    Absent rows and blank/None values propagate as None; a zero denominator makes
    the ratio undefined but preserves its components. Measured zeros stay zero.
    Units, category membership and likelihood choice remain application concerns.
    Source and derived evidence must not be fitted as independent observations.
    """
    definitions = _definitions(observables)
    if observable_id not in definitions:
        raise ValueError(f'Unknown observable: {observable_id}')
    if isinstance(sample_keys, str):
        raise ValueError('sample_keys must be a sequence of column names')
    sample_keys = tuple(sample_keys)
    if not sample_keys or len(set(sample_keys)) != len(sample_keys):
        raise ValueError('sample_keys must be nonempty and unique')
    if set(sample_keys) & {'observable_id', 'value', 'numerator', 'denominator', 'evidence_ids'}:
        raise ValueError('sample_keys conflict with result columns')
    leaves = set()

    def collect(oid):
        operation, operands = definitions[oid]
        if not operation:
            leaves.add(oid)
        for operand in operands:
            collect(operand)

    collect(observable_id)
    groups, evidence_ids = {}, set()
    for row in evidence:
        oid = row['observable_id']
        if oid not in leaves:
            continue
        key = tuple(row[k] for k in sample_keys)
        group = groups.setdefault(key, {})
        eid = row['evidence_id']
        if not eid or eid in evidence_ids or oid in group:
            raise ValueError(f'Duplicate or ambiguous evidence: {eid!r}, {oid}, {key}')
        evidence_ids.add(eid)
        raw = row['value']
        value = None if raw is None or raw == '' else float(raw)
        if value is not None and not math.isfinite(value):
            raise ValueError(f'{eid}: nonfinite measurement; use a blank for missing data')
        group[oid] = dict(value=value, evidence_ids=(eid,))

    results = []
    for key, group in groups.items():
        def resolve(oid):
            if oid in group:
                return group[oid]
            operation, operands = definitions[oid]
            parts = [resolve(x) for x in operands]
            values = [x['value'] for x in parts]
            result = dict(value=None, evidence_ids=tuple(dict.fromkeys(
                eid for part in parts for eid in part['evidence_ids'])))
            if operation == 'ratio':
                result.update(numerator=values[0], denominator=values[1])
            if operation and all(x is not None for x in values):
                if operation == 'sum':
                    result['value'] = sum(values)
                elif values[1] != 0:
                    result['value'] = values[0] / values[1]
                if result['value'] is not None and not math.isfinite(result['value']):
                    raise ValueError(f'{oid}: nonfinite derived value in {key}')
            group[oid] = result
            return result

        results.append(dict(zip(sample_keys, key), observable_id=observable_id,
                            **resolve(observable_id)))
    return results
