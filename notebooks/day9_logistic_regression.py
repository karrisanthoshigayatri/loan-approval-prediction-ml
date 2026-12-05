# =============================================================================
# Day 9 - Logistic Regression
# Loan Approval Prediction System
#
# What this script does:
#   Trains a Logistic Regression model on the preprocessed training data,
#   evaluates it on the test set, and saves results.
#
# Run from project root:
#   python notebooks/day9_logistic_regression.py
# =============================================================================

import pandas as pd
from sklearn.linear_model import LogisticRegression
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
print("DAY 9 — LOGISTIC REGRESSION")
print("=" * 55)
print(f"Training samples : {len(X_train)}")
print(f"Test samples     : {len(X_test)}")
print(f"Features         : {X_train.shape[1]}")

# ── 2. Train model ────────────────────────────────────────────────────────────
# max_iter=1000 ensures convergence on this dataset
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)
print("\nModel trained successfully!")

# ── 3. Predict ────────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)

# ── 4. Evaluate ───────────────────────────────────────────────────────────────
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

# ── 5. What is Logistic Regression? ───────────────────────────────────────────
print("\n" + "=" * 55)
print("WHAT IS LOGISTIC REGRESSION? (Beginner Explanation)")
print("=" * 55)
print("""
Logistic Regression is a classification algorithm that finds
the best straight line (decision boundary) separating two
classes (Approved vs Rejected).

It outputs a PROBABILITY between 0 and 1:
  - Probability > 0.5  → Approved
  - Probability <= 0.5 → Rejected

It is used as the BASELINE model in this project.
Key hyperparameter: max_iter=1000 (how many steps to converge)
""")
