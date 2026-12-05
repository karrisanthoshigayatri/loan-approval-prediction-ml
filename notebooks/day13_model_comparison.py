# =============================================================================
# Day 13 — Model Comparison for Loan Approval Prediction
# =============================================================================
# Run from project root:  python notebooks/day13_model_comparison.py
# =============================================================================

import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)

# 1. Load data
train_df = pd.read_csv("dataset/train_processed.csv")
test_df  = pd.read_csv("dataset/test_processed.csv")
X_train  = train_df.drop("Loan_Status", axis=1)
y_train  = train_df["Loan_Status"]
X_test   = test_df.drop("Loan_Status", axis=1)
y_test   = test_df["Loan_Status"]

scale = (y_train == 0).sum() / (y_train == 1).sum()

# 2. Define all models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42),
    "XGBoost":             XGBClassifier(n_estimators=100, scale_pos_weight=scale,
                                         random_state=42, eval_metric="logloss", verbosity=0),
}

# 3. Train and evaluate all models
results = []
print(f"\n{'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'MacroF1':>10}")
print("-" * 80)

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred    = model.predict(X_test)
    accuracy  = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall    = recall_score(y_test, y_pred, zero_division=0)
    f1        = f1_score(y_test, y_pred, zero_division=0)
    macro_f1  = f1_score(y_test, y_pred, average="macro", zero_division=0)
    results.append({
        "Model": name, "Accuracy": accuracy, "Precision": precision,
        "Recall": recall, "F1 Score": f1, "Macro F1": macro_f1,
    })
    print(f"{name:<25} {accuracy*100:>9.2f}% {precision*100:>9.2f}% "
          f"{recall*100:>9.2f}% {f1*100:>9.2f}% {macro_f1*100:>9.2f}%")

# 4. Save comparison CSV
results_df = pd.DataFrame(results)
results_df.to_csv("models/model_comparison.csv", index=False)
print("\nComparison saved: models/model_comparison.csv")

# 5. Plot model comparison bar chart
metrics    = ["Accuracy", "Precision", "Recall", "F1 Score", "Macro F1"]
x          = np.arange(len(metrics))
width      = 0.2
colors     = ["#2563eb", "#16a34a", "#d97706", "#7c3aed"]

fig, ax = plt.subplots(figsize=(12, 6))
for i, (_, row) in enumerate(results_df.iterrows()):
    vals = [row[m] * 100 for m in metrics]
    ax.bar(x + i * width, vals, width, label=row["Model"], color=colors[i], alpha=0.85)

ax.set_xlabel("Metric", fontsize=12)
ax.set_ylabel("Score (%)", fontsize=12)
ax.set_title("Model Comparison — Loan Approval Prediction", fontsize=14, fontweight="bold")
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(metrics)
ax.legend()
ax.set_ylim(0, 115)
ax.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("reports/model_comparison_chart.png", dpi=150)
print("Chart saved: reports/model_comparison_chart.png")

# 6. Best model
best = results_df.loc[results_df["Accuracy"].idxmax()]
print(f"\nBest Model: {best['Model']} — Accuracy: {best['Accuracy']*100:.2f}%")
