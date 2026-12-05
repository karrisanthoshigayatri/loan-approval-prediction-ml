# =============================================================================
# Day 15 - Confusion Matrix and ROC-AUC Evaluation
# Loan Approval Prediction System
#
# What this script does:
#   Loads the best saved model, generates the confusion matrix heatmap,
#   plots the ROC curve, and saves both to reports/.
#
# Run from project root:
#   python notebooks/day15_confusion_matrix_roc.py
# =============================================================================

import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, roc_auc_score,
    classification_report
)

# ── 1. Load best model and test data ──────────────────────────────────────────
model    = joblib.load("models/best_loan_model.pkl")
test_df  = pd.read_csv("dataset/test_processed.csv")

X_test = test_df.drop("Loan_Status", axis=1)
y_test = test_df["Loan_Status"]

print("=" * 55)
print("DAY 15 — CONFUSION MATRIX AND ROC-AUC")
print("=" * 55)
print(f"Model   : {type(model).__name__}")
print(f"Samples : {len(X_test)}")

# ── 2. Predict ────────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# ── 3. Confusion matrix heatmap ───────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

print(f"\nConfusion Matrix:")
print(f"  True Negatives  (correctly rejected) : {tn}")
print(f"  False Positives (wrongly approved)   : {fp}")
print(f"  False Negatives (wrongly rejected)   : {fn}")
print(f"  True Positives  (correctly approved) : {tp}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Heatmap
cm_df = pd.DataFrame(
    cm,
    index=["Actual Rejected", "Actual Approved"],
    columns=["Predicted Rejected", "Predicted Approved"],
)
sns.heatmap(
    cm_df, annot=True, fmt="d", cmap="Blues",
    linewidths=1, linecolor="grey",
    annot_kws={"size": 16, "weight": "bold"},
    ax=axes[0],
)
axes[0].set_title("Confusion Matrix — Random Forest\n(Test Set: 123 samples)",
                  fontsize=12, fontweight="bold")
axes[0].set_ylabel("Actual Label", fontsize=11)
axes[0].set_xlabel("Predicted Label", fontsize=11)

# Annotations
axes[0].text(0.5, -0.08,
    f"TN={tn}  FP={fp}  FN={fn}  TP={tp}",
    transform=axes[0].transAxes,
    ha="center", fontsize=10, color="#374151"
)

# ── 4. ROC curve ──────────────────────────────────────────────────────────────
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
auc_score = roc_auc_score(y_test, y_prob)

axes[1].plot(fpr, tpr, color="#2563eb", lw=2.5,
             label=f"Random Forest (AUC = {auc_score:.4f})")
axes[1].plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Guess (AUC = 0.50)")
axes[1].fill_between(fpr, tpr, alpha=0.1, color="#2563eb")
axes[1].set_xlim([0.0, 1.0])
axes[1].set_ylim([0.0, 1.05])
axes[1].set_xlabel("False Positive Rate (FPR)", fontsize=11)
axes[1].set_ylabel("True Positive Rate (TPR)", fontsize=11)
axes[1].set_title("ROC Curve — Random Forest",
                  fontsize=12, fontweight="bold")
axes[1].legend(loc="lower right", fontsize=10)
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.suptitle("Model Evaluation — Confusion Matrix and ROC-AUC",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("reports/confusion_matrix_roc.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nChart saved → reports/confusion_matrix_roc.png")

# ── 5. Save ROC-AUC result ────────────────────────────────────────────────────
roc_df = pd.DataFrame([{
    "Model"  : "Random Forest",
    "ROC_AUC": round(auc_score, 4)
}])
roc_df.to_csv("notebooks/roc_auc_results.csv", index=False)
print(f"ROC-AUC score : {auc_score:.4f}")
print("ROC-AUC saved → notebooks/roc_auc_results.csv")

# ── 6. Full classification report ─────────────────────────────────────────────
print("\nClassification Report:")
print(classification_report(y_test, y_pred,
                             target_names=["Rejected", "Approved"]))

# ── 7. What is a Confusion Matrix / ROC-AUC? ─────────────────────────────────
print("=" * 55)
print("WHAT DO THESE METRICS MEAN? (Beginner Explanation)")
print("=" * 55)
print(f"""
CONFUSION MATRIX — breaks predictions into 4 boxes:

  True Positive  ({tp}) : Approved correctly → ✅ Good
  True Negative  ({tn}) : Rejected correctly → ✅ Good
  False Positive ({fp}) : Wrongly approved   → ⚠ Bank risk
  False Negative ({fn}) : Wrongly rejected   → ⚠ Lost customer

ROC-AUC = {auc_score:.4f} ({auc_score*100:.1f}%)
  How well the model ranks approved above rejected.
  1.0 = perfect  |  0.5 = random guessing
  Our score of {auc_score*100:.1f}% is GOOD for this dataset size.
""")
