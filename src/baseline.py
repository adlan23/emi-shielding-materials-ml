"""Baseline EMI candidate workflow: calculation source preserved from the saved notebook."""

import matplotlib
matplotlib.use("Agg")


# Reference notebook cell 2
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from IPython.display import display
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import SVC

print("Libraries loaded successfully.")



# Reference notebook cell 3
from datetime import datetime
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "emc_materials_dataset.csv"

RESULT_ROOT = PROJECT_ROOT / "runs" / ("baseline_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
FIGURES = RESULT_ROOT / "figures"
TABLES = RESULT_ROOT / "tables"

FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Place emc_materials_dataset.csv inside data/raw, or edit DATA_PATH in this cell."
    )

print("Dataset:", DATA_PATH)
print("Results:", RESULT_ROOT)



# Reference notebook cell 5
required_columns = [
    "material_id",
    "formula_pretty",
    "volume",
    "density",
    "formation_energy_per_atom",
    "energy_above_hull",
    "band_gap",
    "total_magnetization",
]

df_raw = pd.read_csv(DATA_PATH)
missing_columns = [column for column in required_columns if column not in df_raw.columns]
if missing_columns:
    raise ValueError(f"Required dataset columns are missing: {missing_columns}")

raw_material_count = len(df_raw)

# Original stability filter.
df = df_raw.loc[df_raw["energy_above_hull"] < 0.1].copy()
stable_material_count = len(df)

# Original heuristic screening label.
df["emi_candidate"] = np.where(
    (df["band_gap"] < 0.1) | (df["total_magnetization"] > 5),
    1,
    0,
)

print("Raw dataset size:", df_raw.shape)
print("Stable/near-stable dataset size:", df.shape)
print("\nEMI heuristic label counts:")
display(df["emi_candidate"].value_counts().rename_axis("emi_candidate").to_frame("count"))



# Reference notebook cell 7
df["density_volume_ratio"] = df["density"] / df["volume"]

df["stability_index"] = (
    df["formation_energy_per_atom"] / (df["energy_above_hull"] + 1e-6)
)

df["energy_density"] = df["formation_energy_per_atom"] * df["density"]
df["volume_energy"] = df["volume"] * df["formation_energy_per_atom"]

features = [
    "density",
    "volume",
    "formation_energy_per_atom",
    "energy_above_hull",
    "density_volume_ratio",
    "stability_index",
    "energy_density",
    "volume_energy",
]

X = df[features]
y = df["emi_candidate"]

print("Number of model descriptors:", len(features))
display(pd.DataFrame({"Model descriptor": features}))



# Reference notebook cell 9
table1 = pd.DataFrame(
    [
        {
            "Dataset stage": "Raw Materials Project dataset",
            "Selection criterion / description": "All extracted inorganic materials before filtering",
            "Value": f"{raw_material_count:,} materials",
        },
        {
            "Dataset stage": "Stable / near-stable subset",
            "Selection criterion / description": "energy_above_hull < 0.1 eV",
            "Value": f"{stable_material_count:,} materials",
        },
        {
            "Dataset stage": "Final ML feature space",
            "Selection criterion / description": "Selected base descriptors + engineered physics-guided descriptors",
            "Value": f"{len(features)} descriptors",
        },
    ]
)

table1_path = TABLES / "Table_1_dataset_summary.csv"
table1.to_csv(table1_path, index=False)

print("MANUSCRIPT OUTPUT - TABLE 1")
display(table1)
print("Saved:", table1_path)



# Reference notebook cell 11
figure1_path = FIGURES / "Figure_1_emi_phase_map.png"

plt.figure(figsize=(8, 6))
scatter = plt.scatter(
    df["band_gap"],
    df["total_magnetization"],
    c=df["emi_candidate"],
    cmap="coolwarm",
    alpha=0.5,
)
plt.xlabel("Band Gap (eV)")
plt.ylabel("Magnetization")
plt.title("EMI Materials Phase Diagram")
plt.colorbar(scatter)
plt.tight_layout()
plt.savefig(figure1_path, dpi=300, bbox_inches="tight")
plt.show()

print("MANUSCRIPT OUTPUT - FIGURE 1")
print("Saved:", figure1_path)



# Reference notebook cell 13
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=200),
    "SVM": SVC(probability=True),
    "Gradient Boosting": GradientBoostingClassifier(),
    "XGBoost": xgb.XGBClassifier(eval_metric="logloss", n_estimators=200),
}

print("Training set:", X_train.shape)
print("Test set:", X_test.shape)
print("Models:", ", ".join(models))



# Reference notebook cell 15
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = []

xgb_model = xgb.XGBClassifier(eval_metric="logloss")

for fold_number, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
    X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
    y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

    xgb_model.fit(X_tr, y_tr)
    prediction = xgb_model.predict(X_te)
    cv_scores.append(accuracy_score(y_te, prediction))

table2 = pd.DataFrame(
    {
        "Fold": [str(number) for number in range(1, 6)] + ["Mean"],
        "Cross-validation score": cv_scores + [float(np.mean(cv_scores))],
    }
)
table2["Cross-validation score"] = table2["Cross-validation score"].round(4)

table2_path = TABLES / "Table_2_cross_validation.csv"
table2.to_csv(table2_path, index=False)

print("MANUSCRIPT OUTPUT - TABLE 2")
display(table2)
print("CV mean accuracy (unrounded):", np.mean(cv_scores))
print("Saved:", table2_path)



# Reference notebook cell 17
model_results = []
figure2_path = FIGURES / "Figure_2_roc_model_comparison.png"

plt.figure(figsize=(8, 6))

for model_name, model in models.items():
    print("Training:", model_name)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    model_results.append([model_name, accuracy, f1, roc_auc])

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.plot(fpr, tpr, label=model_name)

plt.plot([0, 1], [0, 1], "--", color="grey")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()
plt.savefig(figure2_path, dpi=300, bbox_inches="tight")
plt.show()

table3 = pd.DataFrame(
    model_results,
    columns=["Model", "Accuracy", "F1-score", "ROC-AUC"],
).round(4)

table3_path = TABLES / "Table_3_model_performance_comparison.csv"
table3.to_csv(table3_path, index=False)

print("MANUSCRIPT OUTPUT - TABLE 3")
display(table3)
print("Saved:", table3_path)
print("MANUSCRIPT OUTPUT - FIGURE 2")
print("Saved:", figure2_path)



# Reference notebook cell 19
xgb_model.fit(X, y)
print("Original XGBoost model refitted on the full filtered dataset.")



# Reference notebook cell 21
importance = pd.Series(
    xgb_model.feature_importances_,
    index=features,
).sort_values(ascending=False)

descriptor_names = {
    "density": "Density",
    "volume_energy": "Volume-energy",
    "formation_energy_per_atom": "Formation-energy-per-atom",
    "energy_density": "Energy-density",
    "volume": "Volume",
    "density_volume_ratio": "Density-volume-ratio",
    "stability_index": "Stability-index",
    "energy_above_hull": "Energy-above-hull",
}

table4 = pd.DataFrame(
    {
        "Descriptor": [descriptor_names.get(name, name) for name in importance.index],
        "Fraction score": importance.values,
        "Contribution (%)": importance.values * 100,
    }
)
table4["Fraction score"] = table4["Fraction score"].round(4)
table4["Contribution (%)"] = table4["Contribution (%)"].round(2)

table4_path = TABLES / "Table_4_feature_importance.csv"
table4.to_csv(table4_path, index=False)

print("MANUSCRIPT OUTPUT - TABLE 4")
display(table4)
print("Saved:", table4_path)

figure3_path = FIGURES / "Figure_3_feature_importance.png"
plt.figure(figsize=(9, 5))
importance.plot(kind="bar")
plt.xlabel("Descriptor")
plt.ylabel("Feature-importance score")
plt.title("Feature Importance")
plt.tight_layout()
plt.savefig(figure3_path, dpi=300, bbox_inches="tight")
plt.show()

print("MANUSCRIPT OUTPUT - FIGURE 3")
print("Saved:", figure3_path)



# Reference notebook cell 23
explainer = shap.TreeExplainer(xgb_model)

# This reproduces the original random sample of 2,000 materials.
sample_X = X.sample(2000)
shap_values = explainer.shap_values(sample_X)

figure4_path = FIGURES / "Figure_4_shap_summary.png"
shap.summary_plot(shap_values, sample_X, show=False)
plt.tight_layout()
plt.savefig(figure4_path, dpi=300, bbox_inches="tight")
plt.show()

print("MANUSCRIPT OUTPUT - FIGURE 4")
print("Saved:", figure4_path)



# Reference notebook cell 25
figure5_path = FIGURES / "Figure_5_shap_density_dependence.png"

shap.dependence_plot(
    "density",
    shap_values,
    sample_X,
    show=False,
)
plt.tight_layout()
plt.savefig(figure5_path, dpi=300, bbox_inches="tight")
plt.show()

print("MANUSCRIPT OUTPUT - FIGURE 5")
print("Saved:", figure5_path)



# Reference notebook cell 27
df["emi_score"] = xgb_model.predict_proba(X)[:, 1]

top_materials = df.sort_values(by="emi_score", ascending=False).head(30).copy()
top30_path = TABLES / "candidate_ranking_top_30.csv"
top_materials.to_csv(top30_path, index=False)

manuscript_material_ids = [
    "mp-crtdl",  # CuAu
    "mp-crscd",  # FeIr
    "mp-crkvc",  # NiPt
    "mp-crf",    # TaCo2
    "mp-crrth",  # Fe2CuNiPt4
    "mp-crtqw",  # CoRh
    "mp-cuw",    # WC
    "mp-cpiit",  # AgAu
]

top30_ids = set(top_materials["material_id"])
missing_from_top30 = [item for item in manuscript_material_ids if item not in top30_ids]
if missing_from_top30:
    raise ValueError(
        "The following manuscript candidates are not in the reproduced top-30 ranking: "
        f"{missing_from_top30}"
    )

table5 = (
    top_materials.set_index("material_id")
    .loc[manuscript_material_ids]
    .reset_index()
    .loc[
        :,
        [
            "formula_pretty",
            "material_id",
            "density",
            "band_gap",
            "energy_above_hull",
        ],
    ]
    .rename(
        columns={
            "formula_pretty": "Candidate",
            "material_id": "Material ID",
            "density": "Density (g/cm3)",
            "band_gap": "Band gap (eV)",
            "energy_above_hull": "Energy above hull (eV/atom)",
        }
    )
)

table5["Density (g/cm3)"] = table5["Density (g/cm3)"].round(2)
table5["Band gap (eV)"] = table5["Band gap (eV)"].round(2)
table5["Energy above hull (eV/atom)"] = table5[
    "Energy above hull (eV/atom)"
].round(3)

table5_path = TABLES / "Table_5_candidate_materials.csv"
table5.to_csv(table5_path, index=False)

print("MANUSCRIPT OUTPUT - TABLE 5")
display(table5)
print("Saved:", table5_path)
print("Full original top-30 ranking saved:", top30_path)



# Reference notebook cell 29
expected_outputs = [
    table1_path,
    figure1_path,
    table2_path,
    table3_path,
    figure2_path,
    table4_path,
    figure3_path,
    figure4_path,
    figure5_path,
    table5_path,
    top30_path,
]

output_checklist = pd.DataFrame(
    {
        "Output": [path.name for path in expected_outputs],
        "Created": [path.exists() for path in expected_outputs],
        "Folder": [str(path.parent) for path in expected_outputs],
    }
)

display(output_checklist)

if not output_checklist["Created"].all():
    raise RuntimeError("One or more expected outputs were not created.")

print("================================================")
print("BASELINE PIPELINE COMPLETED")
print("All numbered manuscript outputs were created successfully.")
print("Results saved to:", RESULT_ROOT)
print("================================================")

