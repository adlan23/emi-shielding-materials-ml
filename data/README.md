# Data archive — version 1.0.0

- Source: Materials Project (https://materialsproject.org/), author-selected extract supplied in the baseline ZIP, 89,093 records. Cite Jain et al. (2013), doi:10.1063/1.4812323, and the database citations in the accompanying manuscript.
- The supplied source README identifies CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). The authors confirmed that the selected snapshot may be shared subject to the applicable Materials Project terms (https://materialsproject.org/about/terms). The original extract's database-release identifier and retrieval date were not documented in the supplied files.
- raw/emc_materials_dataset.csv is a *column-selected snapshot*, not the byte-identical original CSV: eight analysis-required columns only, all rows and source value strings retained, original row order preserved. The unused elements and fields_not_requested columns are omitted. Parsed values and dtypes were checked exactly against the same columns in the original.
- processed/emi_descriptors_and_labels.csv records the original filter, heuristic label and eight descriptors reproduced by the original notebook preprocessing cells. No model training was performed to generate this file.
- processed/holdout_split.csv records the original unstratified 80:20 split (random_state=42) and partition order. Its test IDs and labels match the supplied sensitivity predictions exactly.
- Source CSV SHA-256: 4a7dc1f85b5cd1ce47ac33c0c116323c3aa5947d413e97d9e12b7360059da322
- Column-selected CSV SHA-256: 8892c14977e4cb3a67ba39525d91ca8448d8444861cd39d50746c97254fa1441
- Original full CSV intentionally remains in the original baseline archive and is not distributed here.
