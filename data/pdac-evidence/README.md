# PDAC evidence tables

These working tables are kept in Bayes-VPop for now:

- [evidence.csv](evidence.csv): 651 rows, with the agreed 13 columns. The 93
  canonical statistics, 544 IMC category counts, and 14 pending endpoints retain
  their original values.
- [observables.csv](observables.csv): formulas, units, constants and implementation
  references. There are 37 implemented mappings, 30 endpoints needing mappings,
  and two proposed conditional CD4/CD8 fractions.
- [scenarios.csv](scenarios.csv): the five protocols currently defined in
  `qspio-pdac`, with the campaign aliases recorded separately.

References starting with `pdac-paper/` or `qspio-pdac/` are relative to those
external repository roots. References starting with `data/pdac-evidence/` are
relative to this repository. Compact IMC extraction records are retained here in
`extracted/vascular-imc/`; its manifest records source and extraction hashes.

## Reading the evidence

`observable_id` joins the evidence to its formula and units. `scenario_id` joins
to an actual protocol. A blank scenario means treatment context or exposure is
unresolved, not that the evidence is untreated. Hwang's untreated subset and
REVOLUTION pretreatment observations use the existing untreated protocol;
population selection and sampling-time alignment still require review.

`statistic` includes mean, SD, IQR, quantiles such as `q0.5`, category counts and
individual measurement types. `canonical` rows come from the reviewed PDAC
corpus; `collected` rows have values but are not yet admitted to that fit.
`pending_extraction`, `not_reported` and `not_applicable` distinguish blank
values. A measured zero is `0`. Filling a blank does not admit evidence to a fit.

Cohort/patient/ROI IDs preserve linkage. IMC rows within an ROI form a single
16-category vector; multiple ROIs share donor parameters. Do not sum patient
counts across these rows. Denominators include all source-annotated cells,
including Artifact, and are not sampled tissue areas. The proposed CD4/CD8
fractions require selecting those two counts and recomputing their denominator.
Do not fit those fractions and the same underlying counts independently.

## Using and maintaining the formulas

Use qualified species names and model-native units. The generated
`pdac-paper/campaign/generated/observables.py:observables` supplies aggregate
species such as `CD8_total_T` and `V_T`. Merge these with required native states,
then apply the referenced target's `compute_observable` with its observation
constants. Model constants for aggregation and target observation constants
have distinct roles. Finally apply the evidence statistic over the eligible
cohort, or use individual predictions in the appropriate likelihood.

Diameter growth uses the trajectory reducer identified in the catalog. Proposed
or missing mappings are not executable fit support. The catalog is a formula
reference, not an arbitrary-code execution interface.

Edit noncanonical rows and additional observable definitions in these CSVs.
Correct canonical summaries or formulas in the PDAC source YAML, then refresh:

```sh
/path/to/pdac-paper/.venv/bin/python data/pdac-evidence/refresh.py \
  --pdac-root /path/to/pdac-paper --check
```

Omit `--check` to regenerate canonical rows/formulas and the scenario catalog.
The refresh preserves additional evidence and observable definitions. The model
checkout defaults to the PDAC checkout's sibling `qspio-pdac`; use `--model-root`
to override it. These are optional application-data checks, separate from the
generic Bayes-VPop tests:

```sh
PDAC_PAPER_ROOT=/path/to/pdac-paper /path/to/pdac-paper/.venv/bin/python \
  -m pytest data/pdac-evidence/test_inventory.py -q -p no:cacheprovider
```

The canonical PDAC fit still reads its existing source corpus.
