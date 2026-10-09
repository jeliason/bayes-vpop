# PDAC evidence tables

These working tables are kept in Bayes-VPop for now:

- [evidence.csv](evidence.csv): 651 rows, with 12 columns. The 93
  canonical statistics, 544 IMC category counts, and 14 pending endpoints retain
  their original values.
- [observables.csv](observables.csv): evidence derivations, model formulas, units,
  constants and implementation references. There are 37 implemented model
  mappings, 32 endpoints needing mappings, and one proposed conditional CD8
  fraction. Evidence derivations do not change model-mapping status.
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
counts across these rows. `imc_total_segmented_cells` sums all 16 source
categories, including Artifact, and is not a sampled tissue area. Raw counts are not tissue
densities. A complete 16-category measurement model is not implemented. ROI
variability needs review; treatment context is unverified, so IMC scenarios remain
blank.
The proposed CD8 fraction selects CD4 and CD8 counts and recomputes their total.
Do not fit it and the same underlying counts independently. CD4's fraction is
its complement and is not a separate catalog endpoint.

Denominators are ordinary observables referenced by ratio definitions. Reconstructible
totals use `sum`; separately reported totals or sampled areas belong in measurement
rows with their own observable IDs and units. There is no dedicated denominator
column in `evidence.csv`. The original reported IMC totals remain in the extraction
snapshot and are checked against the derived sums.

## IMC exposure and annotation investigation

[roi_geometry.json](extracted/vascular-imc/roi_geometry.json) links all 34 retained
ROIs to their `cell_mask.mat` files in the
[Zenodo segmentation archive](https://zenodo.org/records/10246315). Each extracted
member passed its ZIP CRC check; the snapshot records its SHA-256 and dimensions.
At the paper's 1 micrometer/pixel resolution, rectangular mask footprints span
0.25–1.003002 mm². These are not yet verified usable tissue areas: background,
padding and acquisition-boundary conventions need review before treating them
as count exposure. Summed segmented-cell areas are not a substitute.

The [methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250934/) report 5 micrometer
sections and deliberate ROI selection across tissue morphologies. A dense
lymphoid ROI was excluded after segmentation failed. The archive has 35 masks;
the only one absent from the retained counts is specimen 65290, ROI 01 (P4).
That identifies the missing file, but does not independently verify its exclusion
reason. Selection and segmentation can affect both abundance and composition;
extra dispersion alone does not correct systematic selection bias.

[Supplementary Tables S1–S2](https://doi.org/10.1158/0008-5472.32703998)
do not establish prior treatment. Table S2 marks FOXP3 as a failed antibody.
The broad CD4 annotation therefore cannot resolve Tregs. Mapping it to model
`CD4_total_T` (helper, exhausted helper and regulatory cells) remains an assumption;
`CD8_total_T` aggregates effector, exhausted and precursor-exhausted cells.

A candidate expected count for cell type `k` is
`mu_k = A_mm2 * (C_k / V_T_mL) * (5 + d_k_um) * 1e-6 * q_k`.
This extends the existing Jansen CD8 density mapping in `pdac-paper` with area
and an effective detection factor `q_k`. The section-profile approximation,
effective diameter `d_k`, detection factor and representativeness of ROI density
need justification; they are not measured by the mask dimensions. In particular,
an unconstrained detection factor is confounded with absolute abundance.
Geometry is retained as an extraction snapshot for now, without changing fit
eligibility or promoting the candidate mapping to an implemented observable.

## Deriving observables from measurements

`operation` and `operands` describe evidence derivations. Blank fields denote a
direct measurement. `sum` takes at least two observable IDs; `ratio` takes exactly
two, in numerator/denominator order. `operands` is a JSON list inside the CSV
cell. References may point to other derived observables:

| observable_id | operation | operands |
| --- | --- | --- |
| imc_cd4_cd8_count | sum | `["imc_cd4_t_cells", "imc_cd8_t_cells"]` |
| imc_cd8_given_tcells | ratio | `["imc_cd8_t_cells", "imc_cd4_cd8_count"]` |

`model_formula` describes the model-output mapping and `model_mapping_status`
records its implementation status. Neither is evaluated by the evidence resolver.
The absolute ROI counts still lack model mappings. The CD8 fraction retains its
proposed model formula and unresolved annotation and treatment assumptions.

From the repository root, with `src` on the Python path:

```python
import csv
from bayes_vpop.evidence import derive_observable

with open('data/pdac-evidence/evidence.csv', newline='') as f:
    evidence = list(csv.DictReader(f))
with open('data/pdac-evidence/observables.csv', newline='') as f:
    observables = list(csv.DictReader(f))

derived = derive_observable(
    evidence, observables, 'imc_cd8_given_tcells',
    sample_keys=('cohort_id', 'patient_id', 'roi_id', 'scenario_id', 'timepoint'),
)
```

Each returned dictionary contains those context keys, `observable_id`, `value`,
`numerator`, `denominator`, and contributing `evidence_ids`. The 34 ROI rows stay
linked to nine donors. Use the component values for count likelihoods, with the
existing array validators; derived fractions are not additional independent data.
The original all-segmented-cell denominator is not used in this derivation.

Sample keys must identify a single measurement context. Duplicate measurements
fail rather than being pooled. Blank context values match literally; they do not
resolve unknown scenarios or times. Missing rows or blank values propagate as
`None`, while measured zeros remain zero. A zero denominator makes the ratio
`None` but preserves the numerator and denominator, including valid `(0, 0)`
count pairs. Convert missing components to masked array entries during setup.
Contexts with no relevant measurements cannot be inferred and are not emitted.

The same operations support count/area densities and continuous-measurement
ratios. The fit must check component units and their scientific meaning before
choosing a likelihood. Use individual measurements; transforming cohort summary
statistics does not recover individual-level evidence. Cross-time changes and
cross-sample pairings require separate support.

## Connecting to inference

`group_measurements` packs selected columns of derived rows into padded arrays,
grouped by explicit patient keys. It returns the arrays, ordered group keys and
indices back into the derived rows (`-1` for padding). IDs and evidence provenance
remain accessible through those indices. Missing values become NaN; the caller
forms the mask required by its likelihood. No count pooling occurs.

[examples/pdac_counts.py](../../examples/pdac_counts.py) connects this to the
existing grouped beta-binomial and NumPyro model:

```python
from examples.pdac_counts import load_counts, make_imc_model

data = load_counts()  # 9 donors x 4 slots, 34 observed ROIs
model = make_imc_model(data, predict_states, dimension, mode='hierarchical')
```

The application supplies `predict_states(z_mu, z_w)`, evaluating its fixed
virtual-patient bank and returning the six native CD4/CD8 state arrays. Predictions
may be `(V,)` or `(P, V)`; patient-specific predictions follow `data['groups']`.
The example maps these to CD8/(CD4+CD8), sums ROI log likelihoods within donors,
then integrates each donor over equally weighted candidates. Shared and partially
pooled donor concentrations reuse the same model factory and explicit illustrative
priors. The loader rejects mixed scenario/time contexts, since this mapping uses
one probability per candidate and donor across its ROIs.

Run `PYTHONPATH=src python -m examples.pdac_counts` for a table-to-likelihood wiring
check. It requires neither raw images nor the PDAC checkout. Missing components
are masked; measured `(0, 0)` count/total pairs remain observed and contribute no
information. This connection does not assign treatment, execute catalog formula
strings, or run a mechanistic calibration. Population transforms, clinical
alignment and prior choices remain explicit application responsibilities.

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
The refresh preserves additional evidence and observable definitions. Model
formulas for canonical observables are refreshed from source; locally defined
`operation` and `operands` are preserved for those observables too. The model
checkout defaults to the PDAC checkout's sibling `qspio-pdac`; use `--model-root`
to override it. These are optional application-data checks, separate from the
generic Bayes-VPop tests:

```sh
PDAC_PAPER_ROOT=/path/to/pdac-paper /path/to/pdac-paper/.venv/bin/python \
  -m pytest data/pdac-evidence/test_inventory.py -q -p no:cacheprovider
```

The canonical PDAC fit still reads its existing source corpus.
