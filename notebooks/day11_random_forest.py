# =============================================================================
# Day 11 - Random Forest Classifier
# Loan Approval Prediction System
#
# What this script does:
#   Trains a Random Forest model, evaluates it, plots feature importances,
#   and saves the model and results.
#
# Run from project root:
#   python notebooks/day11_random_forest.py
# =============================================================================

import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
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
print("DAY 11 — RANDOM FOREST CLASSIFIER")
print("=" * 55)

# ── 2. Train model ────────────────────────────────────────────────────────────
# n_estimators=100 is a good starting point before GridSearchCV tuning
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    class_weight="balanced",
    random_state=42
)
model.fit(X_train, y_train)
print(f"Model trained!  Trees: {model.n_estimators}  Max depth: {model.max_depth}")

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

# ── 4. Feature importance plot ────────────────────────────────────────────────
importances   = model.feature_importances_
feature_names = [col.replace("num__", "").replace("cat__", "")
                 for col in X_train.columns]
indices = np.argsort(importances)[::-1][:10]   # top 10

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(
    [feature_names[i] for i in indices][::-1],
    importances[indices][::-1],
    color="steelblue", edgecolor="grey"
)
ax.set_xlabel("Importance Score")
ax.set_title("Random Forest — Top 10 Feature Importances",
             fontweight="bold")
ax.grid(axis="x", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("reports/rf_feature_importance.png", dpi=150)
plt.close()
print("\nFeature importance chart saved → reports/rf_feature_importance.png")

# ── 5. Save model ─────────────────────────────────────────────────────────────
joblib.dump(model, "models/random_forest_model.pkl")
print("Model saved → models/random_forest_model.pkl")

# ── 6. What is a Random Forest? ───────────────────────────────────────────────
print("\n" + "=" * 55)
print("WHAT IS A RANDOM FOREST? (Beginner Explanation)")
print("=" * 55)
print("""
A Random Forest is a collection (ensemble) of many Decision
Trees that each vote on the final answer.

How it works:
  1. Build 100+ Decision Trees, each on a random sample
     of the training data (called bootstrapping)
  2. Each tree votes: Approved or Rejected
  3. The majority vote wins

Why it's better than one Decision Tree:
  - Less overfitting (many trees average out errors)
  - More accurate overall
  - Works well with class imbalance (class_weight='balanced')
""")
