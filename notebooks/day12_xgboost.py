# =============================================================================
# Day 12 — XGBoost Classifier for Loan Approval Prediction
# =============================================================================
# Run from project root:  python notebooks/day12_xgboost.py
# =============================================================================

import pandas as pd
import joblib
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix, roc_auc_score
)

# 1. Load processed datasets
train_df = pd.read_csv("dataset/train_processed.csv")
test_df  = pd.read_csv("dataset/test_processed.csv")

X_train = train_df.drop("Loan_Status", axis=1)
y_train = train_df["Loan_Status"]
X_test  = test_df.drop("Loan_Status", axis=1)
y_test  = test_df["Loan_Status"]

# 2. Train XGBoost
print("Training XGBoost...")

# scale_pos_weight handles class imbalance:
# rejected(192) / approved(422) ≈ 0.455 → use inverse for positive class
scale = (y_train == 0).sum() / (y_train == 1).sum()

xgb_model = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    scale_pos_weight=scale,
    random_state=42,
    eval_metric="logloss",
    verbosity=0,
)
xgb_model.fit(X_train, y_train)

# 3. Predict
y_pred  = xgb_model.predict(X_test)
y_proba = xgb_model.predict_proba(X_test)[:, 1]

# 4. Evaluate
accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, zero_division=0)
roc_auc   = roc_auc_score(y_test, y_proba)

print(f"\nXGBoost Results")
print(f"  Accuracy  : {accuracy*100:.2f}%")
print(f"  Precision : {precision*100:.2f}%")
print(f"  Recall    : {recall*100:.2f}%")
print(f"  F1 Score  : {f1*100:.2f}%")
print(f"  ROC-AUC   : {roc_auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 5. Save model
joblib.dump(xgb_model, "models/xgboost_model.pkl")
print("\nModel saved: models/xgboost_model.pkl")

# Key learning:
# XGBoost builds trees SEQUENTIALLY — each new tree focuses on correcting
# the mistakes of all previous trees. This "boosting" approach is very
# powerful and often wins ML competitions. It has the highest Recall (97%)
# in this project, meaning it misses very few approvals.
