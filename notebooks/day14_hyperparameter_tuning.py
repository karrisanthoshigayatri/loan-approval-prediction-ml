# =============================================================================
# Day 14 — Hyperparameter Tuning with GridSearchCV
# Loan Approval Prediction System
# =============================================================================
# Run from project root:  python notebooks/day14_hyperparameter_tuning.py
# =============================================================================

import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report
)

# 1. Load data
train_df = pd.read_csv("dataset/train_processed.csv")
test_df  = pd.read_csv("dataset/test_processed.csv")
X_train  = train_df.drop("Loan_Status", axis=1)
y_train  = train_df["Loan_Status"]
X_test   = test_df.drop("Loan_Status", axis=1)
y_test   = test_df["Loan_Status"]

# 2. Define hyperparameter grid
# We test a range of values for each parameter.
# GridSearchCV will try every combination and find the best.
param_grid = {
    "n_estimators": [100, 200, 300],      # number of trees
    "max_depth"   : [5, 10, None],        # how deep each tree can grow
    "max_features": ["sqrt", "log2"],     # features to consider at each split
}

print("Starting GridSearchCV...")
print(f"Grid size: {3*3*2} combinations × 5 folds = {3*3*2*5} fits")
print("This may take 1-2 minutes...\n")

# 3. Set up GridSearchCV
# cv=5 means 5-fold cross validation on the training set
# scoring='f1_macro' optimises for balanced performance across both classes
rf_base = RandomForestClassifier(
    class_weight="balanced",
    random_state=42,
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid_search = GridSearchCV(
    estimator=rf_base,
    param_grid=param_grid,
    cv=cv,
    scoring="f1_macro",
    n_jobs=-1,          # use all CPU cores
    verbose=1,
)
grid_search.fit(X_train, y_train)

# 4. Best parameters
print(f"\nBest Parameters : {grid_search.best_params_}")
print(f"Best CV Score   : {grid_search.best_score_*100:.2f}%  (macro F1, 5-fold CV)")

# 5. Evaluate best model on test set
best_model = grid_search.best_estimator_
y_pred     = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

print(f"\nTest Set Results (best model)")
print(f"  Accuracy : {accuracy*100:.2f}%")
print(f"  Macro F1 : {macro_f1*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 6. Save best model and info
joblib.dump(best_model, "models/best_random_forest.pkl")

best_info = pd.DataFrame([{
    "Best Model": "Random Forest",
    "Accuracy":   accuracy,
    "Macro F1":   macro_f1,
}])
best_info.to_csv("models/best_model_info.csv", index=False)

print("Saved: models/best_random_forest.pkl")
print("Saved: models/best_model_info.csv")

# Key learning:
# GridSearchCV is like trying every combination of settings to find the best
# one. It prevents us from just guessing — it uses cross-validation to
# objectively score each combination on training data before we ever touch
# the test set. This avoids overfitting the hyperparameters to the test set.
