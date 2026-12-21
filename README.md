# Explainable machine learning and physics-guided feature engineering for interpretable discovery of electromagnetic interference shielding materials

[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25474362.svg)](https://doi.org/10.5281/zenodo.25474362)

**Reproducibility package — version 1.0.1.** This repository accompanies the manuscript; a journal publication DOI is not yet available. Version 1.0.1 updates archival and citation metadata only; the v1.0.0 data snapshot, code and reference results are unchanged.

This repository accompanies the PLOS ONE submission prepared by the authors. It uses calculated structural, thermodynamic, electronic and magnetic properties from the Materials Project to define a heuristic *candidate* classification and compare five supervised classifiers. The labels are not measured shielding effectiveness or evidence of validated EMI shielding performance.

## Reference analyses

- Apply the original stability filter (energy above hull < 0.1 eV/atom), retaining 52,442 of 89,093 records.
- Define candidate class 1 by band gap < 0.1 eV **or** total magnetization > 5; class 0 contains 3,328 entries (6.35%). The label-defining physical properties are not included as predictors.
- Retain four structural/thermodynamic descriptors and four engineered descriptors, as defined in the baseline notebook.
- Compare the original five baseline classifiers on the same 80:20 unstratified holdout (random_state=42); report five-fold stratified XGBoost cross-validation, full-data feature importance and SHAP interpretation, and representative candidates.
- Perform the separate deterministic sensitivity refits on the same holdout, with and without class weighting, evaluation focused on the non-candidate minority class. The unweighted refits are not the archived baseline models, and their scores must not be substituted for the baseline table.

The reference results include 0.9360 mean CV accuracy and baseline Random Forest ROC-AUC 0.7866. The accuracy must be interpreted against severe class imbalance. The class-weighted sensitivity analysis reports minority AP, balanced accuracy and MCC.

## Contents

| Path | Contents |
|---|---|
| `EMI_Baseline_Analysis.ipynb` | Portable notebook with preserved historical outputs and sanitized local paths |
| `src/baseline.py` | Standalone version of the original calculation cells |
| `src/class_weighted_sensitivity.py` | Separate sensitivity refit script; model and evaluation code unchanged |
| `data/emi_reproducibility_data_v1.0.0.zip` | Analysis-required columns for all source rows, filtered features/labels, exact split definitions |
| `results/tables/` | Reference tables extracted from saved notebook outputs; full-precision sensitivity metrics |
| `results/figures/` | All six original saved analysis plots, mapped to the current manuscript |
| `results/figures/submission/` | Six submission TIFFs, supplied with the manuscript |
| `results/supporting/` | Original holdout predictions and sensitivity metadata |
| `src/verify_reference.py` | Lightweight checks of input counts, split ordering and saved sensitivity metrics, without model fitting |
| `docs/` | Provenance, verification and output mapping |

## Environment setup

The notebook metadata identifies Python 3.11.15. Sensitivity metadata records scikit-learn 1.9.0 and XGBoost 3.2.0; exact versions of the other original dependencies are not documented. The requirements file pins those two recorded versions and lists other required dependencies. The package is not a fully tested lockfile.

From the repository root, create a Python 3.11 virtual environment and install requirements:

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m zipfile -e data/emi_reproducibility_data_v1.0.0.zip data
```

The data archive recreates `data/raw/emc_materials_dataset.csv` using the eight analysis-required source columns only, in original record order. The unused columns were removed but the selected parsed values and dtypes were verified exactly against the supplied original. The existing original full extract is retained separately in the authors' internal source archive. This snapshot is not an API refresh. The original notebook's saved raw table dimension includes its two unused columns.

## Reproduce and verify

```bash
python src/verify_reference.py
python src/baseline.py
python src/class_weighted_sensitivity.py
```

Alternatively, launch Jupyter from the repository root and execute the baseline notebook in order. New runs write to timestamped directories in `runs/` and never overwrite the reference outputs. Model training may be computationally expensive, particularly SVM. Run scripts from a clean environment with adequate memory.

The historical baseline did not set all model and SHAP sampling random states. The baseline source deliberately retains these settings, so an unconstrained rerun may differ from the archived performance, explanations and candidate ranking. Archived outputs—not fresh refits—document the reported results. Sensitivity models have fixed random states, but software/version differences can still affect numerical reproduction. No model refit was performed during package preparation: input preprocessing, split alignment and metric recomputation were verified separately.

The notebook and script retain legacy output filenames for traceability. The saved-reference files use current manuscript numbering; see [output map](docs/OUTPUT_MAP.md).

## Data attribution and licensing

The author-supplied baseline README identifies the original extract as Materials Project data under CC BY 4.0. The data archive documents attribution, column selection and checksums; the database release and retrieval date are unknown in the supplied files. The authors confirmed permission to release the code under the MIT License and to redistribute the selected data subject to the Materials Project terms. Code and data licensing are separate; see [LICENSE](LICENSE). Further details: [data notes](data/README.md) and [licensing notice](LICENSE_NOTICE.md).

Citation metadata in CITATION.cff uses the manuscript byline. Cite the versioned repository at https://github.com/adlan23/emi-shielding-materials-ml. The journal article is not represented as published. The verified Zenodo archive for version 1.0.1 is available at [https://doi.org/10.5281/zenodo.25474362](https://doi.org/10.5281/zenodo.25474362). Use this version-specific DOI for reproducibility; the concept DOI [10.5281/zenodo.25474359](https://doi.org/10.5281/zenodo.25474359) refers to all versions.
