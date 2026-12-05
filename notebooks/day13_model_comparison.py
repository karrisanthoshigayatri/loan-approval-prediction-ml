# =============================================================================
# Day 13 - Model Comparison
# Loan Approval Prediction System
#
# What this script does:
#   Trains all four models on the same data, records their metrics side by
#   side, creates a comparison bar chart, and saves everything.
#
# Run from project root:
#   python notebooks/day13_model_comparison.py
# =============================================================================

import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)

# ── 1. Load preprocessed data ─────────────────────────────────────────────────
train_df = pd.read_csv("dataset/train_processed.csv")
test_df  = pd.read_csv("dataset/test_processed.csv")

X_train = train_df.drop("Loan_Status", axis=1)
y_train = train_df["Loan_Status"]
X_test  = test_df.drop("Loan_Status", axis=1)
y_test  = test_df["Loan_Status"]

neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()

print("=" * 60)
print("DAY 13 — MODEL COMPARISON")
print("=" * 60)

# ── 2. Define all four models ─────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest":       RandomForestClassifier(
                               n_estimators=100, max_depth=10,
                               class_weight="balanced", random_state=42),
    "XGBoost":             XGBClassifier(
                               n_estimators=100, max_depth=5,
                               scale_pos_weight=neg_count/pos_count,
                               random_state=42, eval_metric="logloss",
                               verbosity=0),
}

# ── 3. Train, predict, and evaluate each model ────────────────────────────────
results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    results.append({
        "Model"    : name,
        "Accuracy" : round(accuracy_score(y_test, y_pred) * 100, 2),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0) * 100, 2),
        "Recall"   : round(recall_score(y_test, y_pred, zero_division=0) * 100, 2),
        "F1 Score" : round(f1_score(y_test, y_pred, zero_division=0) * 100, 2),
        "ROC-AUC"  : round(roc_auc_score(y_test, y_prob) * 100, 2),
    })
    print(f"  Trained: {name}")

# ── 4. Display results table ──────────────────────────────────────────────────
df_results = pd.DataFrame(results)
print("\n" + "=" * 60)
print("COMPARISON TABLE")
print("=" * 60)
print(df_results.to_string(index=False))

best_model = df_results.loc[df_results["Accuracy"].idxmax(), "Model"]
best_acc   = df_results["Accuracy"].max()
print(f"\n✅ Best model by accuracy: {best_model} ({best_acc}%)")

# ── 5. Save comparison CSV ────────────────────────────────────────────────────
df_results.to_csv("reports/model_comparison_full.csv", index=False)
print("Comparison table saved → reports/model_comparison_full.csv")

# ── 6. Comparison bar chart ───────────────────────────────────────────────────
metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
x       = np.arange(len(metrics))
width   = 0.2
colors  = ["#2563eb", "#16a34a", "#d97706", "#7c3aed"]

fig, ax = plt.subplots(figsize=(13, 6))
for i, (_, row) in enumerate(df_results.iterrows()):
    bars = ax.bar(
        x + i * width,
        [row[m] for m in metrics],
        width,
        label=row["Model"],
        color=colors[i],
        alpha=0.85,
        edgecolor="white",
    )

ax.set_xlabel("Metric", fontsize=12)
ax.set_ylabel("Score (%)", fontsize=12)
ax.set_title("Model Comparison — All Four Classifiers",
             fontsize=14, fontweight="bold")
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 115)
ax.legend(loc="upper right")
ax.grid(axis="y", linestyle="--", alpha=0.4)

# Value labels on bars
for bar_group_start in range(len(df_results)):
    for metric_idx, metric in enumerate(metrics):
        val = df_results.iloc[bar_group_start][metric]
        ax.text(
            metric_idx + bar_group_start * width,
            val + 1.5,
            f"{val:.0f}",
            ha="center", va="bottom", fontsize=7, fontweight="bold"
        )

plt.tight_layout()
plt.savefig("reports/model_comparison_chart.png", dpi=150)
plt.close()
print("Comparison chart saved  → reports/model_comparison_chart.png")
