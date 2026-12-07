# scFlowDiff

scFlowDiff translates single-cell RNA profiles into ATAC accessibility profiles
and ATAC profiles into RNA expression. In the Scheme 1 immune-age pilot, a
shared donor-conditioned Flow generates target cell profiles. The pipeline
aggregates the decoded profiles into donor-level molecular features, which can
be combined with the measured source features in a frozen XAge-Multiomics clock.
The earlier DATP workflow is also available.

## Installation and data preparation

From the repository root, create and activate the environment:

```bash
conda env create -f environment.yml
conda activate scflowdiff
```

Supply the datasets, donor splits, feature tables and any frozen weights locally.
The YAML files specify their expected locations.

| Experiment | Configuration |
|---|---|
| Scheme 1 immune-age pilot | [CIMA development split and input files](configs/downstream/immune_age/scheme1_seed42.yaml) |
| CIMA and OpenProblem full-spectrum translation | [CIMA](configs/translation/cima_seed42.yaml) and [OpenProblem](configs/translation/openproblem_seed42.yaml) |
| Earlier CIMA immune-age workflow | [CIMA immune-age inputs](configs/downstream/immune_age/cima_seed42.yaml) |

Both CIMA workflows also need the original RNA count matrix,
`CIMA_RNA_6484974cells_36326genes_compressed.h5ad`. Set `rna_counts_path`
in the [translation config](configs/translation/cima_seed42.yaml) or
[immune-age config](configs/downstream/immune_age/cima_seed42.yaml) to its
location. The AE reads `layers/counts` by original cell ID and gene name.

## Training and evaluation

Choose a GPU with `CUDA_VISIBLE_DEVICES` and run the command for your experiment:

```bash
# CIMA bidirectional translation
CUDA_VISIBLE_DEVICES=0 bash scripts/run_translation_cima.sh

# OpenProblem bidirectional translation
CUDA_VISIBLE_DEVICES=0 bash scripts/run_translation_openproblem.sh

# CIMA immune-age prediction
CUDA_VISIBLE_DEVICES=0 bash scripts/run_immune_age_cima.sh
```

Each command trains the AE and Flow for 30,000 steps each with batch size 32,
then evaluates the trained models. For full-spectrum translation, the evaluation
batch size is set separately with `evaluation.batch_size`. The immune-age
workflow trains sex-specific AE and Flow models and fits DATP in both
directions. Donor–cell-state groups with fewer than 20 measured source cells
are marked as missing before subsampling.

## Scheme 1 development pilot

The Scheme 1 pilot uses the fixed CIMA 284/32 split and a
shared model. From the repository root, use the existing project Python with
`PYTHONPATH=src`. Run preparation on a host with the two original count files.
Copy the prepared HDF5 pack to another training host and pass `--pack` to use it
without the originals. Preparation writes the molecular audit to
`development.audit.parquet` beside the pack.

```bash
PYTHONPATH=src python -m scflowdiff.cli.run_scheme1 prepare
PYTHONPATH=src python -m scflowdiff.cli.run_scheme1 train-ae --device cuda:0
PYTHONPATH=src python -m scflowdiff.cli.run_scheme1 validate --checkpoint oracle --device cuda:0
PYTHONPATH=src python -m scflowdiff.cli.run_scheme1 train-flow --device cuda:0
PYTHONPATH=src python -m scflowdiff.cli.run_scheme1 validate --device cuda:0
```

The [pilot configuration](configs/downstream/immune_age/scheme1_seed42.yaml)
sets the initial training budgets and the output directory. Pass `--config`,
`--output`, or `--pack` before the subcommand to override its defaults. Validation
produces feature predictions, standardized errors, and donor-swap summaries
under `outputs/scheme1/seed42/validation/`. The optional `clock` command takes
locked source and target feature tables and an existing Fusion clock directory.

The pilot AE uses batches of 32. Set `settings.preload_counts: false` to stream
CSR counts from disk on hosts with limited RAM. The Flow uses a separate batch
size of 128 and one donor projection per translation direction. During M1b, each
fourth update uses two donor–state groups per direction. Each direction visits
its eligible groups once in shuffled order before starting another pass.
The Stage 2 log and checkpoints record group coverage. Both Flow checkpoints
store EMA weights for validation.

M1b supervises the union of molecular targets in each observed training state.
Validation and clock inputs use the sex-specific panels. The validation feature
directory contains both `predicted_target.parquet` (joint decoding) and
`predicted_target_source_mask.parquet` (source masked during decoding).

## Outputs

| Experiment | Evaluation directory |
|---|---|
| CIMA translation | `outputs/translation/cima/seed42_cell_split_80_10_10_counts/evaluation/` |
| OpenProblem translation | `outputs/translation/openproblem/seed42_cell_split_80_10_10/evaluation/` |
| CIMA immune age | `outputs/downstream/immune_age/cima/seed42_donor_split_316_78_endpoint/<direction>/evaluation/` |

For translation, open `translation_full_feature_summary.md` for the bidirectional
metrics. For immune age, `<direction>` is `rna_to_atac` or `atac_to_rna`.
Each directory contains `<cohort>_age_predictions.tsv` for individual donors
and `<cohort>_age_metrics.tsv` for the cohort. Both directions evaluate
`cima78`. RNA→ATAC also evaluates `rna_only27`, and ATAC→RNA evaluates
`atac_only7`.

## Model weights

| Path under `pretrained/` | Use |
|---|---|
| `translation/cima/seed42/` | AE, bidirectional Flow and latent normalization statistics for full-spectrum CIMA translation. |
| `downstream/immune_age/seed42/shared/scflowdiff/{female,male}/` | Sex-specific AE, Flow and latent normalization statistics for the CIMA immune-age feature panels. |
| `downstream/immune_age/seed42/{rna_to_atac,atac_to_rna}/{female,male}/datp/` | DATP models that map pooled target latents and measured source features to target clock features. |
| `downstream/immune_age/seed42/clocks/{female,male}/{RNA,ATAC,Fusion}/` | Frozen XAge clocks, ordered feature lists and medians for single-modality and combined age prediction. |

## Reference server

| Component | Configuration |
|---|---|
| GPU | 2 × NVIDIA H100 PCIe, 80 GB each |
| CPU | 2 × AMD EPYC 9554, 128 physical cores and 256 threads in total |
| System memory | 755 GiB usable RAM |
| Software | Python 3.10.20, PyTorch 2.5.1, CUDA 12.1 (PyTorch build) |
