# =============================================================================
# Day 14 - GridSearchCV Hyperparameter Tuning and Best Model Selection
# Loan Approval Prediction System
# =============================================================================
# HOW TO RUN:
#   python notebooks/day14_best_model.py
#   (This may take 2–5 minutes due to GridSearchCV cross-validation)
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (accuracy_score, classification_report,
                             f1_score, roc_auc_score)
import joblib
from pathlib import Path

ROOT        = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
MODELS_DIR  = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("  Day 14 - GridSearchCV & Best Model Selection")
print("=" * 60)

# ── Load data ─────────────────────────────────────────────────
train_df = pd.read_csv(DATASET_DIR / "train_processed.csv")
test_df  = pd.read_csv(DATASET_DIR / "test_processed.csv")

X_train = train_df.drop("Loan_Status", axis=1)
y_train = train_df["Loan_Status"]
X_test  = test_df.drop("Loan_Status", axis=1)
y_test  = test_df["Loan_Status"]

print(f"\nTraining samples : {len(X_train)}")
print(f"Test samples     : {len(X_test)}")

# ── What is GridSearchCV? ────────────────────────────────────
print("""
WHAT IS GRIDSEARCHCV?
----------------------
GridSearchCV automatically tries every combination of hyperparameters
you specify and finds the best combination using cross-validation.

Cross-validation (cv=5):
  Splits the training data into 5 folds.
  Trains on 4 folds, evaluates on 1.
  Repeats 5 times → averages the score.
  This gives a reliable estimate without touching the test set.

Hyperparameters being tuned:
  n_estimators  : number of trees [100, 200, 300]
  max_depth     : maximum tree depth [None, 5, 10]
  min_samples_split: minimum samples to split [2, 5, 10]
""")

# ── Define parameter grid ─────────────────────────────────────
param_grid = {
    "n_estimators"    : [100, 200, 300],
    "max_depth"       : [5, 10, None],
    "min_samples_split": [2, 5, 10],
}

print(f"Total combinations to try: "
      f"{len(param_grid['n_estimators']) * len(param_grid['max_depth']) * len(param_grid['min_samples_split'])}"
      f" × 5 folds = "
      f"{len(param_grid['n_estimators']) * len(param_grid['max_depth']) * len(param_grid['min_samples_split']) * 5} fits")
print("\nRunning GridSearchCV (this takes 2-5 minutes)...")

# ── Run GridSearchCV ──────────────────────────────────────────
base_rf = RandomForestClassifier(
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

grid_search = GridSearchCV(
    estimator=base_rf,
    param_grid=param_grid,
    cv=5,
    scoring="f1_macro",         # optimise for Macro F1 (balances both classes)
    n_jobs=-1,
    verbose=1,
)
grid_search.fit(X_train, y_train)

# ── Best parameters ───────────────────────────────────────────
print(f"\nBest parameters found:")
for param, value in grid_search.best_params_.items():
    print(f"  {param:<22} : {value}")
print(f"\nBest cross-validation Macro F1 : {grid_search.best_score_*100:.2f}%")

# ── Evaluate best model on test set ──────────────────────────
best_model = grid_search.best_estimator_
y_pred  = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]

acc     = accuracy_score(y_test, y_pred)
macro_f1= f1_score(y_test, y_pred, average="macro")
roc_auc = roc_auc_score(y_test, y_proba)

print(f"\nTEST SET RESULTS (Best Model):")
print(f"  Accuracy  : {acc*100:.2f}%")
print(f"  Macro F1  : {macro_f1*100:.2f}%")
print(f"  ROC-AUC   : {roc_auc:.4f}")
print(f"\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred, target_names=["Rejected","Approved"]))

# ── Cross-validation on best model ───────────────────────────
cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring="accuracy")
print(f"5-Fold CV Accuracy: {cv_scores.mean()*100:.2f}% (+/- {cv_scores.std()*100:.2f}%)")

# ── Save best model ───────────────────────────────────────────
joblib.dump(best_model, MODELS_DIR / "best_loan_model.pkl")
joblib.dump(best_model, MODELS_DIR / "best_random_forest.pkl")

best_info = pd.DataFrame([{
    "Best Model" : "Random Forest",
    "Accuracy"   : round(acc, 4),
    "Macro F1"   : round(macro_f1, 4),
    **{k: v for k, v in grid_search.best_params_.items()}
}])
best_info.to_csv(MODELS_DIR / "best_model_info.csv", index=False)

print(f"\nBest model saved → models/best_loan_model.pkl")
print(f"Best model saved → models/best_random_forest.pkl")
print(f"Best model info  → models/best_model_info.csv")
print("Day 14 complete. Best model selected using GridSearchCV.")
