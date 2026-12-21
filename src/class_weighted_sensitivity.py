from pathlib import Path
import json
import os
import sys
import time
os.environ.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             matthews_corrcoef, precision_recall_curve, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

root = Path(__file__).resolve().parents[1]
from datetime import datetime
out = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else root / "runs" / ("sensitivity_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
out.mkdir(parents=True, exist_ok=False)
notebook = json.loads((root / "EMI_Baseline_Analysis.ipynb").read_text(encoding="utf-8"))
namespace = {"pd": pd, "np": np, "DATA_PATH": root / "data/raw/emc_materials_dataset.csv", "display": lambda _: None}
for cell_no in (5, 7):
    exec("".join(notebook["cells"][cell_no]["source"]), namespace)
X, y = namespace["X"], namespace["y"]
assert len(X) == 52442 and y.value_counts().to_dict() == {1: 49114, 0: 3328}
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42)
weights = compute_sample_weight("balanced", y_train)
minority = 1 - y_test
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=4),
    "SVM": SVC(cache_size=750, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "XGBoost": xgb.XGBClassifier(eval_metric="logloss", n_estimators=200, random_state=42, n_jobs=4),
}
meta = {"train_n": len(y_train), "test_n": len(y_test), "minority_train_n": int((1-y_train).sum()),
        "minority_test_n": int(minority.sum()), "prevalence": float(minority.mean()),
        "sklearn": sklearn.__version__, "xgboost": xgb.__version__,
        "class_weights": {str(c): float(weights[np.flatnonzero(y_train.to_numpy()==c)[0]]) for c in (0,1)}}
(out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print(meta, flush=True)
results = []
predictions = pd.DataFrame({"material_id": namespace["df"].loc[y_test.index, "material_id"], "candidate_label": y_test})
fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.55), sharex=True, sharey=True, layout="constrained")
colors = ["#0072B2", "#D55E00", "#7A5195", "#00875E", "#A87500"]
for (name, template), color in zip(models.items(), colors):
    for (treatment, sample_weight), ax in zip([("Unweighted", None), ("Class-weighted", weights)], axes):
        start = time.monotonic()
        print("Fitting", name, treatment, flush=True)
        model = clone(template)
        if sample_weight is None:
            model.fit(X_train, y_train)
        else:
            model.fit(X_train, y_train, sample_weight=sample_weight)
        scores = -model.decision_function(X_test) if name == "SVM" else model.predict_proba(X_test)[:, 0]
        pred = model.predict(X_test)
        ap = average_precision_score(minority, scores)
        results.append({"model": name, "fit": treatment, "ap": ap,
                        "balanced_accuracy": balanced_accuracy_score(y_test, pred),
                        "mcc": matthews_corrcoef(y_test, pred),
                        "minority_recall": recall_score(minority, 1 - pred),
                        "roc_auc": roc_auc_score(minority, scores)})
        precision, recall, _ = precision_recall_curve(minority, scores)
        ax.step(recall, precision, where="post", color=color, linewidth=1.15, label=f"{name} ({ap:.3f})")
        predictions[f"{name} | {treatment} | class 0 score"] = scores
        predictions[f"{name} | {treatment} | prediction"] = pred
        print(results[-1], f"in {time.monotonic()-start:.1f} s", flush=True)
for idx, (ax, title) in enumerate(zip(axes, ["Unweighted", "Class-weighted"])):
    ax.axhline(minority.mean(), color="#555", linestyle="--", linewidth=1, label=f"No skill ({minority.mean():.3f})")
    ax.set(xlim=(0,1), ylim=(0,1.02), xlabel="Recall", title=f"({'ab'[idx]}) {title}")
    ax.grid(alpha=.15)
    ax.legend(loc="upper right", fontsize=6.5, framealpha=.92)
axes[0].set_ylabel("Precision")
fig.savefig(out / "Figure_2b_Minority_Precision_Recall.png", dpi=360, facecolor="white")
pd.DataFrame(results).to_csv(out / "metrics.csv", index=False)
predictions.to_csv(out / "holdout_predictions.csv", index=False)
