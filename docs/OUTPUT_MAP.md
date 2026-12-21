# Archived reference outputs and current PLOS ONE manuscript numbering

Source: manuscript version dated 17 December 2026.

| Current manuscript | Original archived filename / notebook output | Repository reference |
|---|---|---|
| Table 1 | Table 1 dataset summary | results/tables/Table_1_dataset_summary.csv |
| Table 2 | Table 2 cross-validation | results/tables/Table_2_cross_validation.csv |
| Table 3 | Table 3 baseline model performance | results/tables/Table_3_baseline_model_performance.csv |
| Table 4 | S2 sensitivity metrics.csv | results/tables/Table_4_class_weighted_sensitivity_full_precision.csv |
| Table 5 | Baseline Table 4 feature importance | results/tables/Table_5_feature_importance.csv |
| Table 6 | Baseline Table 5 representative candidates | results/tables/Table_6_representative_candidates.csv |
| Table 7 | Literature evidence / experimental benchmark table | Manuscript literature citations, not a model-generated artifact |
| Fig 1 | Baseline phase map | results/figures/Fig1_emi_phase_map.png |
| Fig 2 | Baseline ROC | results/figures/Fig2_baseline_ROC.png |
| Fig 3 | S2 Figure_2b_Minority_Precision_Recall.png | results/figures/Fig3_minority_precision_recall.png |
| Fig 4 | Baseline Fig 3 feature importance | results/figures/Fig4_feature_importance.png |
| Fig 5 | Baseline Fig 4 SHAP summary | results/figures/Fig5_SHAP_summary.png |
| Fig 6 | Baseline Fig 5 SHAP density dependence | results/figures/Fig6_SHAP_density_dependence.png |

Submission TIFFs provided independently in results/figures/submission/Fig1.tif through Fig6.tif, inspected alongside the corresponding source plots. PNGs are extracted from the notebook's saved display images or copied from S2; TIFFs are the supplied submission figure files, not newly generated images.

Table 1's manuscript describes the raw count as approximately 89,000; its exact archived count is 89,093. Table 5's saved display values for percentage contributions show minor floating point display artifacts, retained in the reference CSV. Table 4 stores original full precision and supplementary recall and ROC-AUC; use the manuscript's four-decimal rounding.

The baseline notebook exports a separate top-30 candidate ranking CSV on a rerun. The source ZIP contains the notebook and dataset, but not the separately saved top-30 CSV; it only includes the saved display of the eight representative candidates. The full top-30 archived values are therefore not independently recoverable without that output or rerunning the original model. No top-30 ranking has been invented or recreated in this archived version.
