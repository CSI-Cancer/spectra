# SPECTRA

SPECTRA is a weakly supervised transformer that learns from the rare circulating cells imaged in a patient's blood sample. It is trained only on patient-level labels (cancer or non-cancer). Attribution traces each prediction back to the individual cells that carry it.

The input is enrichment-free whole-slide immunofluorescence of peripheral blood, stained for DAPI, pan-cytokeratin (CK), CD45/CD31 (one shared channel) and vimentin. Each slide is reduced to its 10,000 most anomalous events. Each event is described by a 512-dimensional image embedding from a self-supervised encoder (BLUE v2). SPECTRA reads the filtered events of a patient as one bag.

This repository contains the analysis code for the paper.

## Cohort

- **Primary analysis:** 2,550 individuals with 13 cancer types or non-cancer reference controls.
  - Training: 1,793 (1,689 cancers, 104 controls).
  - Held-out test: 757 (713 cancers, 44 controls).
- **Reserved controls:** 103 further non-cancer individuals (lung-nodule work-up and BRCA-variant carriers), used only for the context-specific adaptation analyses.

## Data

Zenodo: DOI to be added.

The release covers the held-out test set: the primary tube of each of the 757 primary test individuals and of the 31 test individuals of the adaptation comparisons (1,551 slides). For every rare-event candidate it provides the BLUE v2 embedding, the filter scores that define the model input, cell position and morphology, a frozen cell-type call, SPECTRA's per-cell attribution (model-input cells of the primary analysis) and a 75 × 75 pixel four-channel 10x image of every model-input cell. `slides.csv` gives each slide's cancer type (or non-cancer group) and patient-level SPECTRA score. The release contains no patient identifiers. Its own README describes the file layout.

SPECTRA's input cells are the events that pass three filters:

- image-quality score (probability unusable) ≤ 0.465;
- leukocyte score < 0.9;
- mean CK, CD45/CD31 or vimentin intensity ≥ 5,000 (16-bit).

## Repository layout

| Folder | Content |
|---|---|
| `src/spectra/` | Library: data loading, bag construction, normalization, evaluation |
| `model/architectures/` | SPECTRA transformer; ABMIL, additive MIL, mean pooling, CLAM-SB and CLAM-MB baselines; LoRA |
| `model/pipeline/` | Cohort preparation, fitting-only normalizers, training runtime and source fits |
| `model/training_cv/`, `model/depth_comparison/` | Three-fold training cross-validation, final three-seed refit, depth comparison |
| `model/test_evaluation/` | Single evaluation of the locked model on the held-out test set |
| `model/bootstrap_ci/`, `model/batch_effects/`, `model/allgroup_oof/` | Confidence intervals, scanner and batch checks, all-tube supplementary endpoint |
| `baselines/` | Matched MIL baselines, cell-count baseline, CK-gated and CTC-like count comparators, reference-distance rule for cell-type calls |
| `attribution/` | AttnLRP attribution, Leiden atlas of attributed cells, attribution sanity checks, population Shapley values, cluster analyses |
| `robustness/` | Study, site and acquisition checks, cell and population removal, composition baselines, CK-gate grid, permutation tests |
| `adaptation/` | Context-specific adaptation (lung-nodule work-up, BRCA-variant carriers) |
| `validation/` | Imaging mass cytometry and single-cell copy-number analyses of attributed populations |
| `imaging/` | Cell-image extraction and display transform |
| `cohort/` | Control-population policy and cohort tables |
| `data_release/` | Export of the Zenodo release |
| `figures/code/` | Figure and supplementary-table code |

Analysis scripts write their outputs to `runs/` and `analyses/`, which are not part of the repository.

## Installation

```bash
pip install -e .
```

Python 3.10 or later. Training used one NVIDIA GPU. The imaging mass cytometry analyses additionally use `readimc` (`pip install -e .[imc]`) and OpenIMC.

## Configuration

Machine-specific locations are read from environment variables:

| Variable | Used for |
|---|---|
| `SPECTRA_DATA_ROOT` | Per-slide embedding, image-quality and source caches |
| `SPECTRA_SLIDE_TABLE` | Slide table |
| `SPECTRA_BLUE_ROOT` | Per-slide BLUE v2 event tables |
| `SPECTRA_10X_ROOT`, `SPECTRA_10X_ARCHIVES`, `SPECTRA_40X_ROOT` | Raw 10x and 40x image frames (cell images only) |
| `SPECTRA_IMC_ROOT`, `OPENIMC` | Imaging mass cytometry acquisitions and the OpenIMC executable |
| `SPECTRA_CNV_H5` | Single-cell copy-number profiles |
| `BLUEV2_CLASSIFIER`, `BLUEV2_ENCODER`, `BLUEV2_REFERENCE_*`, `BLUEV2_TRAINING_SHEET` | Frozen BLUE v2 cell-type classifier, encoder, labelled reference cells and encoder training-slide list |
| `CELL_EXT_REFERENCE`, `NATURE_FIGURE_SKILL` | Optional: reference display transform and figure layout checks |
| `SPECTRA_RELEASE_DIR`, `SPECTRA_SHARED_OUT` | Output folders for the data release and report copies |

The scripts expect the per-slide caches from which the Zenodo release was exported. To start from the release, map each slide's embeddings and filter scores onto that layout.

## License

USC Research License (USC-RL v4.0); see [LICENSE](LICENSE). Use is permitted for academic research, non-commercial educational and non-profit purposes. Commercial use, including internal research or evaluation by a commercial entity, requires a license from the USC Stevens Center for Innovation (info@stevens.usc.edu).

## Citation

To be added on publication.
