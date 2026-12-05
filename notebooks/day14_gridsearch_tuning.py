# =============================================================================
# Day 14 - GridSearchCV Hyperparameter Tuning
# Loan Approval Prediction System
#
# What this script does:
#   Uses GridSearchCV to find the best hyperparameters for a Random Forest,
#   saves the best model, records the best params, and shows the improvement.
#
# NOTE: This script may take 2-5 minutes to run.
#
# Run from project root:
#   python notebooks/day14_gridsearch_tuning.py
# =============================================================================

import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, make_scorer
)

# ── 1. Load preprocessed data ─────────────────────────────────────────────────
train_df = pd.read_csv("dataset/train_processed.csv")
test_df  = pd.read_csv("dataset/test_processed.csv")

X_train = train_df.drop("Loan_Status", axis=1)
y_train = train_df["Loan_Status"]
X_test  = test_df.drop("Loan_Status", axis=1)
y_test  = test_df["Loan_Status"]

print("=" * 60)
print("DAY 14 — GRIDSEARCHCV HYPERPARAMETER TUNING")
print("=" * 60)

# ── 2. Baseline model (before tuning) ─────────────────────────────────────────
baseline = RandomForestClassifier(n_estimators=100, random_state=42)
baseline.fit(X_train, y_train)
base_pred = baseline.predict(X_test)
base_acc  = accuracy_score(y_test, base_pred)
print(f"\nBaseline accuracy (n_estimators=100, default params): {base_acc*100:.2f}%")

# ── 3. Define hyperparameter grid ─────────────────────────────────────────────
param_grid = {
    "n_estimators" : [100, 200, 300],
    "max_depth"    : [5, 10, None],
    "class_weight" : ["balanced", None],
    "max_features" : ["sqrt", "log2"],
}

print(f"\nParameter grid:")
for k, v in param_grid.items():
    print(f"  {k}: {v}")
print(f"\nTotal combinations: "
      f"{np.prod([len(v) for v in param_grid.values()])}")
print("Running GridSearchCV with 5-fold cross-validation...")
print("(This may take 2–5 minutes)\n")

# ── 4. Run GridSearchCV ───────────────────────────────────────────────────────
# scoring='f1' because we care about both Approved and Rejected predictions
rf = RandomForestClassifier(random_state=42)

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    scoring="f1",
    cv=5,
    n_jobs=-1,          # use all CPU cores
    verbose=1,
)
grid_search.fit(X_train, y_train)

# ── 5. Best parameters ────────────────────────────────────────────────────────
best_params = grid_search.best_params_
best_score  = grid_search.best_score_

print("\n" + "=" * 60)
print("GRIDSEARCHCV RESULTS")
print("=" * 60)
print(f"Best CV F1 score : {best_score * 100:.2f}%")
print(f"Best parameters  :")
for k, v in best_params.items():
    print(f"  {k}: {v}")

# ── 6. Evaluate best model on test set ───────────────────────────────────────
best_model = grid_search.best_estimator_
y_pred     = best_model.predict(X_test)
y_prob     = best_model.predict_proba(X_test)[:, 1]

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, zero_division=0)
roc_auc   = roc_auc_score(y_test, y_prob)

print(f"\nTEST SET RESULTS (Best Model)")
print(f"  Accuracy  : {accuracy  * 100:.2f}%")
print(f"  Precision : {precision * 100:.2f}%")
print(f"  Recall    : {recall    * 100:.2f}%")
print(f"  F1 Score  : {f1        * 100:.2f}%")
print(f"  ROC-AUC   : {roc_auc   * 100:.2f}%")
print(f"\nImprovement over baseline: "
      f"{(accuracy - base_acc) * 100:+.2f}% accuracy")

# ── 7. Save best model and info ───────────────────────────────────────────────
joblib.dump(best_model, "models/best_random_forest.pkl")
print("\nBest model saved → models/best_random_forest.pkl")

best_info = pd.DataFrame([{
    "Best Model": "Random Forest",
    "Accuracy"  : round(accuracy, 4),
    "Macro F1"  : round(f1_score(y_test, y_pred, average="macro"), 4),
    **best_params
}])
best_info.to_csv("models/best_model_info.csv", index=False)
print("Best model info  → models/best_model_info.csv")

# ── 8. What is GridSearchCV? ──────────────────────────────────────────────────
print("\n" + "=" * 60)
print("WHAT IS GRIDSEARCHCV? (Beginner Explanation)")
print("=" * 60)
print("""
GridSearchCV automatically tries EVERY combination of
hyperparameters you give it and finds the best one.

Hyperparameters are settings you choose BEFORE training:
  n_estimators = how many trees (100, 200, 300)
  max_depth    = how deep each tree can grow (5, 10, None)
  class_weight = how to handle class imbalance

For each combination, it uses k-fold cross-validation:
  - Splits training data into 5 parts
  - Trains on 4 parts, validates on 1 part
  - Repeats 5 times, averages the score
  - Picks the combination with the best average score

This finds the best model WITHOUT overfitting to test data.
""")
