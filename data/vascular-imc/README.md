# Vascular-niche IMC application

**Deferred exploration.** The current project scope is synthetic validation of
the inference machinery. These downloaded assets and preliminary mappings are
retained for reference and are not part of the active calibration or validation
campaign. No real-data population fit was performed.

Source: [Zenodo 10246315](https://zenodo.org/records/10246315), annotated
`PDAC_IMC_Seurat_FINAL.rds`, published MD5 `15ec99bbead85380c395319b32e99098`.
The downloaded file's MD5 was verified. Raw downloads and the full extracted
metadata live in the ignored `raw/` directory.

The inspected object has **144,976 cells, 9 donors, 34 annotated ROIs, and 16
cell-type labels**. This resolves an audit ambiguity: 35 ROIs are present in the
raw archive inventory, but 34 in the analyzed cell object. P4 has source ROIs
02–04; ROI 01 is absent from the cell object. The reason is not established.
No extra or zero-count ROI is fabricated for the missing region.

Metadata fields `ROIs_Short`, `ROIs_Long`, and `Cell_Types` provide donor/ROI
linkage and category assignments. `area` is a segmented-cell area, not the
sampled tissue area. The object has no clinical treatment or enrollment fields.

## First endpoint and model connection

Use the author's CD8+ and CD4+ T-cell assignments. Their sum is the conditional
denominator; other cell labels and artifacts are excluded. This retains 17,166
cells, grouped into nine donors and their ROIs. It does not measure T cells as a
fraction of all tissue cells or absolute density.

`examples/vascular_imc.py` supplies differentiable adapters from the paper's
PDAC state counts and its 38-output emulator. Total CD8 includes effector,
exhausted, and progenitor-exhausted states. Total CD4 includes helper,
exhausted-helper, and regulatory states. The emulator mapping uses baseline
CD8 density at index 2 and reconstructs total CD4 density as index 19 / 0.875
+ index 21. These share the same section correction, which cancels in the ratio.
This is an explicit observation assumption: marker classification and capture
must correspond to those cell groups. It does not equate CD44-high macrophages
with M2 cells, stromal/ECM labels with CAF counts, or vessel labels with VEGF.

Mapped source files, read-only in `bayes-vpop-paper`, with SHA-256:

- `tools/observable_definitions.py`: `1e1e9744647883936e5f921b4942971027731ba15e6c100b1db7726d1bd45f68`
- `data/calibration_targets.csv`: `e78456235cbc7636b29ce1766c441007fd06ac50ea9b26e80a1360fdce25d079`
- `data/pdac/observables.py`: `5aaf4b76dbe46a6914d87bbac6739bd101aa08ad0cd8df60df7df5f3f82659be`

## Observation check and scope

The within-donor ROI homogeneity check finds excess variation in four of nine
donors after Bonferroni correction (1,999 parametric replicates). Region-specific
biology, spatial clustering, sampling, or annotation differences could contribute.
The test does not determine a unique explanation. Donor pooling alone does not
make a homogeneous multinomial sampling assumption adequate.

Prepared donor counts are for inspection and future model comparison. Before a
mechanistic fit, model the region-level variation (for example, a conditional
beta-binomial or logistic-normal ROI layer), retaining shared donor parameters
and integrating each donor's full record once. Check the observation model
against the measured ROI variation. This is within-study tissue variation and
does not require adding the deferred between-study random effects.

The cohort is resected, ROI-selected tissue. Untreated status is not established
by the inspected object; a baseline untreated-population fit would require that
verification or a justified treatment model. Do not import the benchmark's
synthetic eligibility rule. No population fit or claim of clinical calibration
has been made for these data.

## Reproduce

```sh
Rscript examples/extract_imc_metadata.R \
  data/vascular-imc/raw/PDAC_IMC_Seurat_FINAL.rds data/vascular-imc/raw
python examples/vascular_imc.py \
  --metadata data/vascular-imc/raw/cell_metadata.csv \
  --rds data/vascular-imc/raw/PDAC_IMC_Seurat_FINAL.rds \
  --output output/vascular-imc/prepared
```

The output directory must be new. Outputs preserve full per-ROI cell-type counts,
the reduced CD4/CD8 count matrices and donor indices, checksums, and the sampling
diagnostic. No Seurat installation is needed to read the metadata slot with R.
