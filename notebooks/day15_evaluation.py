# =============================================================================
# Day 15 - Confusion Matrix and ROC-AUC Evaluation
# =============================================================================
# What this script does:
#   1. Loads the best saved model (Random Forest)
#   2. Generates and saves a confusion matrix heatmap PNG
#   3. Generates and saves a ROC curve PNG
#   4. Saves all metrics to CSV
#
# How to run (from project root):
#   python notebooks/day15_evaluation.py
# =============================================================================

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, classification_report
)

# ── Load data and model ───────────────────────────────────────────────────────
test_df  = pd.read_csv("dataset/test_processed.csv")
X_test   = test_df.drop("Loan_Status", axis=1)
y_test   = test_df["Loan_Status"]

model = joblib.load("models/best_loan_model.pkl")
print("=" * 60)
print("  DAY 15 — CONFUSION MATRIX AND ROC-AUC EVALUATION")
print("=" * 60)
print(f"  Model   : {type(model).__name__}")
print(f"  Samples : {len(X_test)}")

# ── Predictions ───────────────────────────────────────────────────────────────
y_pred  = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]   # probability of Approved (class 1)

# ── Metrics ───────────────────────────────────────────────────────────────────
accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, zero_division=0)
roc_auc   = roc_auc_score(y_test, y_proba)

print("\n  EVALUATION METRICS")
print(f"  Accuracy  : {accuracy  * 100:.2f}%")
print(f"  Precision : {precision * 100:.2f}%")
print(f"  Recall    : {recall    * 100:.2f}%")
print(f"  F1 Score  : {f1        * 100:.2f}%")
print(f"  ROC-AUC   : {roc_auc   * 100:.2f}%")

print("\n  CLASSIFICATION REPORT")
print(classification_report(y_test, y_pred,
                             target_names=["Rejected (0)", "Approved (1)"]))

# ── 1. Confusion Matrix PNG ───────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Predicted\nRejected", "Predicted\nApproved"],
    yticklabels=["Actual\nRejected",    "Actual\nApproved"],
    linewidths=1,
    linecolor="white",
    cbar=False,
    ax=ax,
    annot_kws={"size": 18, "weight": "bold"},
)
ax.set_title("Confusion Matrix — Random Forest\n(Loan Approval Prediction)",
             fontsize=12, fontweight="bold", pad=14)

# Annotate what each quadrant means
labels = [
    (0, 0, "True Negative\n(Correct Reject)",  "white"),
    (0, 1, "False Positive\n(Wrong Approve)",   "black"),
    (1, 0, "False Negative\n(Wrong Reject)",    "black"),
    (1, 1, "True Positive\n(Correct Approve)",  "white"),
]
for row, col, lbl, color in labels:
    ax.text(col + 0.5, row + 0.78, lbl,
            ha="center", va="center", fontsize=7.5,
            color=color, style="italic")

plt.tight_layout()
fig.savefig("reports/confusion_matrix.png", dpi=150)
plt.close()
print("  Confusion matrix PNG saved → reports/confusion_matrix.png")

# ── 2. ROC Curve PNG ──────────────────────────────────────────────────────────
fpr, tpr, thresholds = roc_curve(y_test, y_proba)

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(fpr, tpr, color="#2563eb", lw=2.5,
        label=f"Random Forest (AUC = {roc_auc:.4f})")
ax.plot([0, 1], [0, 1], color="#94a3b8", lw=1.5,
        linestyle="--", label="Random Classifier (AUC = 0.50)")
ax.fill_between(fpr, tpr, alpha=0.08, color="#2563eb")
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
ax.set_ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11)
ax.set_title("ROC Curve — Random Forest\n(Loan Approval Prediction)",
             fontsize=13, fontweight="bold")
ax.legend(loc="lower right", fontsize=10)
ax.grid(linestyle="--", alpha=0.4)
plt.tight_layout()
fig.savefig("reports/roc_curve.png", dpi=150)
plt.close()
print("  ROC curve PNG saved → reports/roc_curve.png")

# ── 3. Save metrics CSV ───────────────────────────────────────────────────────
metrics_df = pd.DataFrame([{
    "Model"    : "Random Forest",
    "Accuracy" : round(accuracy, 4),
    "Precision": round(precision, 4),
    "Recall"   : round(recall, 4),
    "F1 Score" : round(f1, 4),
    "ROC_AUC"  : round(roc_auc, 4),
    "TN"       : int(cm[0, 0]),
    "FP"       : int(cm[0, 1]),
    "FN"       : int(cm[1, 0]),
    "TP"       : int(cm[1, 1]),
}])
metrics_df.to_csv("reports/day15_evaluation_metrics.csv", index=False)
print("  Metrics CSV saved → reports/day15_evaluation_metrics.csv")
print("=" * 60)
