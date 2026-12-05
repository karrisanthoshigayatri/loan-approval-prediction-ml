# =============================================================================
# Day 10 - Decision Tree Classifier
# Loan Approval Prediction System
#
# What this script does:
#   Trains a Decision Tree model, evaluates it, visualises the tree structure,
#   and saves the model and results.
#
# Run from project root:
#   python notebooks/day10_decision_tree.py
# =============================================================================

import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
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
print("DAY 10 — DECISION TREE CLASSIFIER")
print("=" * 55)

# ── 2. Train model ────────────────────────────────────────────────────────────
# max_depth=5 avoids overfitting on this small dataset
model = DecisionTreeClassifier(max_depth=5, random_state=42)
model.fit(X_train, y_train)
print("Model trained successfully!")
print(f"Tree depth : {model.get_depth()}")
print(f"Leaf nodes : {model.get_n_leaves()}")

# ── 3. Predict and evaluate ───────────────────────────────────────────────────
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

# ── 4. Visualise tree ─────────────────────────────────────────────────────────
feature_names = [col.replace("num__", "").replace("cat__", "")
                 for col in X_train.columns]
fig, ax = plt.subplots(figsize=(22, 8))
plot_tree(
    model,
    feature_names=feature_names,
    class_names=["Rejected", "Approved"],
    filled=True,
    rounded=True,
    fontsize=8,
    ax=ax,
)
plt.title("Decision Tree — Loan Approval Prediction (max_depth=5)",
          fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("reports/decision_tree_plot.png", dpi=100)
plt.close()
print("\nTree visualisation saved → reports/decision_tree_plot.png")

# ── 5. Save model ─────────────────────────────────────────────────────────────
joblib.dump(model, "models/decision_tree_model.pkl")
print("Model saved → models/decision_tree_model.pkl")

# ── 6. What is a Decision Tree? ───────────────────────────────────────────────
print("\n" + "=" * 55)
print("WHAT IS A DECISION TREE? (Beginner Explanation)")
print("=" * 55)
print("""
A Decision Tree asks YES/NO questions about the data and
follows branches until it reaches a decision (leaf node).

Example:
  Is Credit_History == 1?
    YES → Is ApplicantIncome > 3000?
           YES → APPROVED
           NO  → REJECTED
    NO  → REJECTED

Advantage : Easy to understand and visualise
Weakness  : Can overfit (memorise training data)
Solution  : Limit max_depth (we used max_depth=5)
""")
