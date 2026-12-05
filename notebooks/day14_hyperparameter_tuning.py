# =============================================================================
# Day 14 - Hyperparameter Tuning with GridSearchCV
# Loan Approval Prediction System
#
# HOW TO RUN:
#   python notebooks/day14_hyperparameter_tuning.py
#   (Run from the project root: Loan-Approval-Prediction/)
#
# NOTE: GridSearchCV tries many combinations — may take 2-5 minutes.
# =============================================================================

import pandas as pd
import joblib
from sklearn.ensemble      import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics       import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report
)

# ── 1. Load preprocessed data ─────────────────────────────────────────────────
train_df = pd.read_csv("dataset/train_processed.csv")
test_df  = pd.read_csv("dataset/test_processed.csv")

X_train = train_df.drop("Loan_Status", axis=1)
y_train = train_df["Loan_Status"]
X_test  = test_df.drop("Loan_Status", axis=1)
y_test  = test_df["Loan_Status"]

print("=" * 60)
print("DAY 14 — HYPERPARAMETER TUNING (GridSearchCV)")
print("=" * 60)

# ── 2. What is Hyperparameter Tuning? ────────────────────────────────────────
print("""
WHAT IS HYPERPARAMETER TUNING?
  Hyperparameters are settings you choose BEFORE training:
    n_estimators  : how many trees to build
    max_depth     : how deep each tree can grow
    class_weight  : how to handle the 68/32 class imbalance

  GridSearchCV:
    - Tries EVERY combination of hyperparameters you list
    - Uses cross-validation (5 folds) to evaluate each combination
    - Picks the combination with the best average score
    - Prevents overfitting to a single train/test split

  Example: 3 values × 3 values × 2 values = 18 combinations
           × 5 folds = 90 model fits
""")

# ── 3. Baseline (before tuning) ───────────────────────────────────────────────
baseline = RandomForestClassifier(random_state=42)
baseline.fit(X_train, y_train)
base_acc = accuracy_score(y_test, baseline.predict(X_test))
print(f"Baseline (default params) accuracy : {base_acc*100:.2f}%")

# ── 4. Define parameter grid ──────────────────────────────────────────────────
param_grid = {
    "n_estimators" : [100, 200, 300],
    "max_depth"    : [5, 10, None],
    "class_weight" : ["balanced", None],
}

total_combos = 1
for v in param_grid.values():
    total_combos *= len(v)
print(f"\nSearching {total_combos} combinations × 5 folds = "
      f"{total_combos * 5} model fits...")
print("Please wait...\n")

# ── 5. Run GridSearchCV ───────────────────────────────────────────────────────
rf = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(
    estimator  = rf,
    param_grid = param_grid,
    cv         = 5,
    scoring    = "f1_macro",   # optimise for balanced performance across classes
    n_jobs     = -1,           # use all available CPU cores
    verbose    = 1,
)
grid_search.fit(X_train, y_train)

# ── 6. Results ────────────────────────────────────────────────────────────────
print("\n── BEST PARAMETERS FOUND ─────────────────────────────")
for param, value in grid_search.best_params_.items():
    print(f"  {param:<15} : {value}")
print(f"\n  Best CV Macro F1 : {grid_search.best_score_*100:.2f}%")

# ── 7. Evaluate best model on test set ───────────────────────────────────────
best_model = grid_search.best_estimator_
y_pred     = best_model.predict(X_test)

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, zero_division=0)
macro_f1  = f1_score(y_test, y_pred, average="macro", zero_division=0)

print("\n── TUNED MODEL RESULTS (Test Set) ───────────────────")
print(f"  Accuracy   : {accuracy*100:.2f}%  (was {base_acc*100:.2f}% before tuning)")
print(f"  Precision  : {precision*100:.2f}%")
print(f"  Recall     : {recall*100:.2f}%")
print(f"  F1 Score   : {f1*100:.2f}%")
print(f"  Macro F1   : {macro_f1*100:.2f}%")

print("\n── CLASSIFICATION REPORT ─────────────────────────────")
print(classification_report(y_test, y_pred,
                             target_names=["Rejected", "Approved"]))

# ── 8. Cross-validation score of best model ──────────────────────────────────
cv_scores = cross_val_score(best_model, X_train, y_train, cv=5,
                            scoring="accuracy")
print(f"── 5-FOLD CROSS-VALIDATION ACCURACY ─────────────────")
for i, score in enumerate(cv_scores, 1):
    print(f"  Fold {i}: {score*100:.2f}%")
print(f"  Mean  : {cv_scores.mean()*100:.2f}%  (±{cv_scores.std()*100:.2f}%)")

# ── 9. Save best model ────────────────────────────────────────────────────────
joblib.dump(best_model, "models/best_loan_model.pkl")
joblib.dump(best_model, "models/best_random_forest.pkl")

best_info = pd.DataFrame([{
    "Best Model": "Random Forest",
    "Accuracy"  : accuracy,
    "Macro F1"  : macro_f1,
}])
best_info.to_csv("models/best_model_info.csv", index=False)

print("\nBest model saved → models/best_loan_model.pkl")
print("Best model saved → models/best_random_forest.pkl")
print("Best model info  → models/best_model_info.csv")
print("\nDay 14 complete!")
print("Next: Day 15 — Confusion Matrix and ROC-AUC")
