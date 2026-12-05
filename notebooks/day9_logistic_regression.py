# =============================================================================
# Day 9 — Logistic Regression for Loan Approval Prediction
# =============================================================================
# Run from project root:  python notebooks/day9_logistic_regression.py
# =============================================================================

import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)

# 1. Load processed datasets
train_df = pd.read_csv("dataset/train_processed.csv")
test_df  = pd.read_csv("dataset/test_processed.csv")

X_train = train_df.drop("Loan_Status", axis=1)
y_train = train_df["Loan_Status"]
X_test  = test_df.drop("Loan_Status", axis=1)
y_test  = test_df["Loan_Status"]

# 2. Train Logistic Regression
print("Training Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train, y_train)

# 3. Predict
y_pred = lr_model.predict(X_test)

# 4. Evaluate
accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, zero_division=0)

print(f"\nLogistic Regression Results")
print(f"  Accuracy  : {accuracy*100:.2f}%")
print(f"  Precision : {precision*100:.2f}%")
print(f"  Recall    : {recall*100:.2f}%")
print(f"  F1 Score  : {f1*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 5. Save model
joblib.dump(lr_model, "models/logistic_regression_model.pkl")
print("\nModel saved: models/logistic_regression_model.pkl")

# Key learning:
# Logistic Regression is a linear model — it finds the best straight-line
# boundary between Approved and Rejected applicants in feature space.
# It's simple, fast, and interpretable, making it a good baseline.
