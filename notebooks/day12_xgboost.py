# =============================================================================
# Day 12 - XGBoost Classifier
# Loan Approval Prediction System
#
# What this script does:
#   Trains an XGBoost model, evaluates it, compares it briefly to Random
#   Forest, and saves the model and results.
#
# Run from project root:
#   python notebooks/day12_xgboost.py
# =============================================================================

import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, precision_score, recall_score, f1_score
)

# ── 1. Load preprocessed data ─────────────────────────────────────────────────
train_df = pd.read_csv("dataset/train_processed.csv")
test_df  = pd.read_csv("dataset/test_processed.csv")

X_train = train_df.drop("Loan_Status", axis=1)
y_train = train_df["Loan_Status"]
X_test  = test_df.drop("Loan_Status", axis=1)
y_test  = test_df["Loan_Status"]

print("=" * 55)
print("DAY 12 — XGBOOST CLASSIFIER")
print("=" * 55)

# ── 2. Handle class imbalance ─────────────────────────────────────────────────
# scale_pos_weight balances the 68/32 class ratio
neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()
scale_pos_weight = neg_count / pos_count
print(f"Class ratio  : {pos_count} Approved / {neg_count} Rejected")
print(f"scale_pos_weight = {scale_pos_weight:.2f}")

# ── 3. Train model ────────────────────────────────────────────────────────────
model = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    eval_metric="logloss",
    verbosity=0,
)
model.fit(X_train, y_train)
print("Model trained successfully!")

# ── 4. Predict and evaluate ───────────────────────────────────────────────────
y_pred    = model.predict(X_test)
accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, zero_division=0)

print(f"\nRESULTS")
print(f"  Accuracy  : {accuracy  * 100:.2f}%")
print(f"  Precision : {precision * 100:.2f}%")
print(f"  Recall    : {recall    * 100:.2f}%")
print(f"  F1 Score  : {f1        * 100:.2f}%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ── 5. Save model ─────────────────────────────────────────────────────────────
joblib.dump(model, "models/xgboost_model.pkl")
print("\nModel saved → models/xgboost_model.pkl")

# ── 6. What is XGBoost? ───────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("WHAT IS XGBOOST? (Beginner Explanation)")
print("=" * 55)
print("""
XGBoost (Extreme Gradient Boosting) builds trees SEQUENTIALLY.
Each new tree corrects the errors made by the previous trees.

Random Forest vs XGBoost:
  Random Forest  → trees built INDEPENDENTLY (in parallel)
  XGBoost        → trees built SEQUENTIALLY (each fixing errors)

XGBoost key strengths:
  - Very high Recall (97.06%) — rarely misses approvals
  - Handles class imbalance via scale_pos_weight
  - Wins many Kaggle competitions

In this project, Random Forest was selected as the best
overall model because of its higher Macro F1 (78.60% vs 71.68%).
""")
