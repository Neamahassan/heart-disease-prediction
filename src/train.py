import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay)
from xgboost import XGBClassifier
from data import load_data, NUM_COLS, CAT_COLS, FEATURES, ROOT

warnings.filterwarnings("ignore")
SEED = 42
(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "reports").mkdir(exist_ok=True)


df = load_data()
X, y = df[FEATURES], df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
print(f"Train: {X_train.shape} | Test: {X_test.shape} | Positive rate: {y.mean():.2%}")

# ---------- 2) Preprocessing ----------
numeric = Pipeline([("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())])
categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore"))])
preprocess = ColumnTransformer([("num", numeric, NUM_COLS),
                                ("cat", categorical, CAT_COLS)])


models = {
    "Logistic Regression": (LogisticRegression(max_iter=2000, random_state=SEED),
                            {"clf__C": [0.01, 0.1, 1, 10]}),
    "Random Forest": (RandomForestClassifier(random_state=SEED),
                      {"clf__n_estimators": [100, 300], "clf__max_depth": [3, 5, None],
                       "clf__min_samples_leaf": [1, 3]}),
    "XGBoost": (XGBClassifier(eval_metric="logloss", random_state=SEED),
                {"clf__n_estimators": [100, 200], "clf__max_depth": [2, 3, 4],
                 "clf__learning_rate": [0.03, 0.1]}),
    "SVM": (SVC(probability=True, random_state=SEED),
            {"clf__C": [0.1, 1, 10], "clf__kernel": ["rbf", "linear"]}),
}


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scoring = {"f1": "f1", "roc_auc": "roc_auc", "recall": "recall"}
fitted, rows = {}, []
for name, (clf, grid) in models.items():
    pipe = Pipeline([("prep", preprocess), ("clf", clf)])
    gs = GridSearchCV(pipe, grid, cv=cv, scoring=scoring, refit="f1", n_jobs=-1)
    gs.fit(X_train, y_train)
    i = gs.best_index_
    fitted[name] = gs.best_estimator_
    
    pred = gs.predict(X_test)
    proba = gs.predict_proba(X_test)[:, 1]
    rows.append({
        "model": name, "best_params": gs.best_params_,
        "cv_f1": gs.cv_results_["mean_test_f1"][i],
        "cv_roc_auc": gs.cv_results_["mean_test_roc_auc"][i],
        "cv_recall": gs.cv_results_["mean_test_recall"][i],
        "test_accuracy": accuracy_score(y_test, pred),
        "test_precision": precision_score(y_test, pred),
        "test_recall": recall_score(y_test, pred),
        "test_f1": f1_score(y_test, pred),
        "test_roc_auc": roc_auc_score(y_test, proba),
    })
    print(f"{name:20s} CV-F1={rows[-1]['cv_f1']:.3f}  Test-F1={rows[-1]['test_f1']:.3f}  "
          f"Test-AUC={rows[-1]['test_roc_auc']:.3f}")

results = pd.DataFrame(rows).sort_values("cv_f1", ascending=False)
results.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)


best_name = results.iloc[0]["model"]
best = fitted[best_name]
print(f"\nBest model (by CV F1): {best_name}")


fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_estimator(best, X_test, y_test, display_labels=["Healthy", "Disease"],
                                      cmap="Blues", ax=ax)
ax.set_title(f"Confusion Matrix - {best_name}")
fig.savefig(ROOT / "reports" / "confusion_matrix.png", dpi=150, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(6, 5))
for name, est in fitted.items():
    RocCurveDisplay.from_estimator(est, X_test, y_test, name=name, ax=ax)
ax.plot([0, 1], [0, 1], "k--", alpha=.4)
ax.set_title("ROC Curves (Test set)")
fig.savefig(ROOT / "reports" / "roc_curves.png", dpi=150, bbox_inches="tight")


pi = permutation_importance(best, X_test, y_test, scoring="f1", n_repeats=20,
                            random_state=SEED, n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(6, 5))
imp.plot.barh(ax=ax)
ax.set_title(f"Permutation Importance - {best_name}")
ax.set_xlabel("Drop in F1 when feature is shuffled")
fig.savefig(ROOT / "reports" / "feature_importance.png", dpi=150, bbox_inches="tight")


joblib.dump({"model": best, "model_name": best_name, "features": FEATURES},
            ROOT / "models" / "heart_model.joblib")
best_row = results.iloc[0].drop("best_params").to_dict()
with open(ROOT / "reports" / "best_model_metrics.json", "w") as f:
    json.dump({k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
               for k, v in best_row.items()}, f, indent=2)
print("Saved: models/heart_model.joblib + reports/*")
