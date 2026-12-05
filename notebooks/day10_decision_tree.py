# =============================================================================
# Day 10 — Decision Tree Classifier for Loan Approval Prediction
# =============================================================================
# Run from project root:  python notebooks/day10_decision_tree.py
# =============================================================================

import pandas as pd
import joblib
from sklearn.tree import DecisionTreeClassifier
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

# 2. Train Decision Tree
print("Training Decision Tree...")
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)

# 3. Predict
y_pred = dt_model.predict(X_test)

# 4. Evaluate
accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, zero_division=0)

print(f"\nDecision Tree Results")
print(f"  Accuracy  : {accuracy*100:.2f}%")
print(f"  Precision : {precision*100:.2f}%")
print(f"  Recall    : {recall*100:.2f}%")
print(f"  F1 Score  : {f1*100:.2f}%")
print(f"  Tree Depth: {dt_model.get_depth()}")
print(f"  Leaf Nodes: {dt_model.get_n_leaves()}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 5. Save model
joblib.dump(dt_model, "models/decision_tree_model.pkl")
print("\nModel saved: models/decision_tree_model.pkl")

# Key learning:
# A Decision Tree makes decisions by asking yes/no questions about features.
# It's easy to visualise and interpret, but tends to overfit without depth
# limits. Random Forest fixes this by averaging many trees together.
