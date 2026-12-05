# =============================================================================
# Day 14 - GridSearchCV Hyperparameter Tuning for Loan Approval Prediction
# =============================================================================
# What this script does:
#   1. Loads the preprocessed training and test datasets
#   2. Runs GridSearchCV on Random Forest with a parameter grid
#   3. Prints the best parameters found
#   4. Evaluates the best model on the test set
#   5. Saves the best model and its info
#
# How to run (from project root):
#   python notebooks/day14_gridsearch.py
#
# NOTE: GridSearchCV tries many combinations — may take 1–3 minutes.
# =============================================================================

import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report
)

# ── Load data ─────────────────────────────────────────────────────────────────
train_df = pd.read_csv("dataset/train_processed.csv")
test_df  = pd.read_csv("dataset/test_processed.csv")

X_train = train_df.drop("Loan_Status", axis=1)
y_train = train_df["Loan_Status"]
X_test  = test_df.drop("Loan_Status", axis=1)
y_test  = test_df["Loan_Status"]

print("=" * 60)
print("  DAY 14 — GRIDSEARCHCV HYPERPARAMETER TUNING")
print("=" * 60)
print(f"  Training samples : {len(X_train)}")

# ── Parameter grid ────────────────────────────────────────────────────────────
# We test these combinations to find which settings give the best accuracy.
# n_estimators : number of trees (more = better but slower)
# max_depth    : how deep each tree can grow (deeper = more complex)
param_grid = {
    "n_estimators" : [100, 200, 300],
    "max_depth"    : [5, 10, 15],
    "class_weight" : ["balanced"],
}

total_combos = (len(param_grid["n_estimators"]) *
                len(param_grid["max_depth"]) *
                len(param_grid["class_weight"]))
print(f"  Parameter combos : {total_combos}")
print(f"  Cross-validation : 5-fold")
print(f"  Total fits       : {total_combos * 5}")
print("\n  Running GridSearchCV... (this may take 1–3 minutes)")

# ── GridSearchCV ──────────────────────────────────────────────────────────────
# cv=5         : 5-fold cross-validation
# scoring='f1' : optimise for F1 score (better for imbalanced data)
# n_jobs=-1    : use all CPU cores for speed
base_model = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(
    estimator=base_model,
    param_grid=param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1,
    verbose=1,
)
grid_search.fit(X_train, y_train)

# ── Best parameters ───────────────────────────────────────────────────────────
print("\n  BEST PARAMETERS FOUND:")
for param, value in grid_search.best_params_.items():
    print(f"    {param:<20} : {value}")
print(f"\n  Best CV F1 Score  : {grid_search.best_score_*100:.2f}%")

# ── Evaluate best model ───────────────────────────────────────────────────────
best_model = grid_search.best_estimator_
y_pred     = best_model.predict(X_test)

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, zero_division=0)
macro_f1  = f1_score(y_test, y_pred, average="macro", zero_division=0)

print("\n  TEST SET RESULTS (Best Model)")
print(f"  Accuracy  : {accuracy  * 100:.2f}%")
print(f"  Precision : {precision * 100:.2f}%")
print(f"  Recall    : {recall    * 100:.2f}%")
print(f"  F1 Score  : {f1        * 100:.2f}%")
print(f"  Macro F1  : {macro_f1  * 100:.2f}%")

print("\n  CLASSIFICATION REPORT")
print(classification_report(y_test, y_pred,
                             target_names=["Rejected", "Approved"]))

# ── Save best model ───────────────────────────────────────────────────────────
joblib.dump(best_model, "models/best_random_forest.pkl")

best_info = pd.DataFrame([{
    "Best Model": "Random Forest",
    "Accuracy"  : round(accuracy, 4),
    "Macro F1"  : round(macro_f1, 4),
    **grid_search.best_params_,
}])
best_info.to_csv("models/best_model_info.csv", index=False)

print("  Best model saved → models/best_random_forest.pkl")
print("  Best model info  → models/best_model_info.csv")
print("=" * 60)
