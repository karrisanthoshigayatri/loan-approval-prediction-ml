# =============================================================================
# Day 16 - Feature Importance Analysis & Model Explainability
# Loan Approval Prediction System
#
# What this script does:
#   1. Loads the best saved model (Random Forest) — no retraining
#   2. Extracts feature importances from the model
#   3. Plots a horizontal bar chart of the top 10 features
#   4. Saves the chart and CSV results to reports/
#   5. Uses SHAP to explain individual predictions (if shap is installed)
#
# How to run:
#   Open a terminal in VS Code, activate your virtual environment, then run:
#       python notebooks/day16_feature_importance_explainability.py
#   (Run from the project root: Loan-Approval-Prediction/)
# =============================================================================

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Resolve project paths (works from project root OR from notebooks/)
# ---------------------------------------------------------------------------
_cwd = Path.cwd()
_candidates = [_cwd, _cwd.parent]

PROJECT_ROOT = None
for _c in _candidates:
    if (
        (_c / "models" / "best_loan_model.pkl").is_file()
        and (_c / "dataset" / "train_processed.csv").is_file()
    ):
        PROJECT_ROOT = _c.resolve()
        break

if PROJECT_ROOT is None:
    raise FileNotFoundError(
        "Cannot find the project root. Make sure you run this script from "
        "Loan-Approval-Prediction/ or from Loan-Approval-Prediction/notebooks/"
    )

MODELS_DIR  = PROJECT_ROOT / "models"
DATASET_DIR = PROJECT_ROOT / "dataset"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

MODEL_PATH      = MODELS_DIR  / "best_loan_model.pkl"
TRAIN_DATA_PATH = DATASET_DIR / "train_processed.csv"
TEST_DATA_PATH  = DATASET_DIR / "test_processed.csv"

print("=" * 60)
print("Project root :", PROJECT_ROOT)
print("Model file   :", MODEL_PATH.name)
print("=" * 60)

# ---------------------------------------------------------------------------
# 2. Load the best saved model (no retraining)
# ---------------------------------------------------------------------------
model = joblib.load(MODEL_PATH)
print(f"\nLoaded model : {type(model).__name__}")
print(f"Model params : n_estimators={model.n_estimators}, "
      f"max_depth={model.max_depth}")

# ---------------------------------------------------------------------------
# 3. Load processed data and extract feature names
# ---------------------------------------------------------------------------
train_df = pd.read_csv(TRAIN_DATA_PATH)
test_df  = pd.read_csv(TEST_DATA_PATH)

X_train = train_df.drop("Loan_Status", axis=1)
y_train = train_df["Loan_Status"]

X_test  = test_df.drop("Loan_Status", axis=1)
y_test  = test_df["Loan_Status"]

# Clean up the prefixes added by the ColumnTransformer so names are readable
# e.g. "num__ApplicantIncome" -> "ApplicantIncome"
#      "cat__Gender_Male"     -> "Gender_Male"
raw_feature_names = X_train.columns.tolist()

def clean_feature_name(name: str) -> str:
    """Remove 'num__' and 'cat__' prefixes for display."""
    for prefix in ("num__", "cat__"):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name

display_names = [clean_feature_name(n) for n in raw_feature_names]

print(f"\nTotal features : {len(display_names)}")
print("Feature list   :", display_names)

# ---------------------------------------------------------------------------
# 4. Extract feature importances (Random Forest uses .feature_importances_)
# ---------------------------------------------------------------------------
importances = model.feature_importances_          # shape: (n_features,)
indices     = np.argsort(importances)[::-1]       # descending order

# Build a tidy results DataFrame
importance_df = pd.DataFrame({
    "Feature"    : [display_names[i] for i in indices],
    "Importance" : importances[indices],
    "Raw_Column" : [raw_feature_names[i] for i in indices],
})

print("\n--- All Feature Importances (ranked) ---")
print(importance_df[["Feature", "Importance"]].to_string(index=False))

# Save full results to CSV
importance_csv_path = REPORTS_DIR / "feature_importance_results.csv"
importance_df.to_csv(importance_csv_path, index=False)
print(f"\nFull importance table saved -> {importance_csv_path}")

# ---------------------------------------------------------------------------
# 5. Plot Top 10 Feature Importances (horizontal bar chart)
# ---------------------------------------------------------------------------
TOP_N = 10
top_df = importance_df.head(TOP_N).iloc[::-1]   # reverse so top bar is highest

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.barh(
    top_df["Feature"],
    top_df["Importance"],
    color=plt.cm.RdYlGn(np.linspace(0.3, 0.9, TOP_N)),  # green gradient
    edgecolor="grey",
    height=0.6,
)

# Add value labels on each bar
for bar, val in zip(bars, top_df["Importance"]):
    ax.text(
        val + 0.002,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.4f}",
        va="center",
        fontsize=9,
    )

ax.set_xlabel("Importance Score", fontsize=12)
ax.set_title(
    "Top 10 Feature Importances\n(Random Forest — Loan Approval Prediction)",
    fontsize=13,
    fontweight="bold",
)
ax.set_xlim(0, top_df["Importance"].max() * 1.18)
ax.grid(axis="x", linestyle="--", alpha=0.5)
plt.tight_layout()

chart_path = REPORTS_DIR / "feature_importance_chart.png"
fig.savefig(chart_path, dpi=150)
plt.show()
print(f"Chart saved -> {chart_path}")

# ---------------------------------------------------------------------------
# 6. Beginner-friendly explanation of results
# ---------------------------------------------------------------------------
top1 = importance_df.iloc[0]["Feature"]
top2 = importance_df.iloc[1]["Feature"]
top3 = importance_df.iloc[2]["Feature"]

print("\n" + "=" * 60)
print("WHAT DO FEATURE IMPORTANCES MEAN? (Beginner Explanation)")
print("=" * 60)
print(f"""
Feature importance tells us HOW MUCH each piece of information
contributed to the model's loan approval decisions.

A higher score = the model relied on that feature more.
A score of 0   = the model ignored that feature.

Your Top 3 most important features:
  1. {top1:<30} <- Most influential
  2. {top2:<30}
  3. {top3:<30}

What this means in plain English:
  - Credit_History is almost always the top feature in loan
    approval models. If an applicant has a good credit history
    (value = 1), they are much more likely to get approved.
  - Income-related features (ApplicantIncome, LoanAmount) tell
    the model whether the applicant can afford repayments.
  - Loan_Amount_Term affects how long repayments stretch — longer
    terms can lower monthly burden but increase total interest.
  - Property_Area features show that location matters:
    Semiurban and Urban applicants are approved more often.
  - Gender, Dependents, and Self_Employed features have lower
    importance, meaning they had less effect on predictions.
""")

# ---------------------------------------------------------------------------
# 7. SHAP Explainability (individual prediction explanations)
# ---------------------------------------------------------------------------
print("=" * 60)
print("SHAP EXPLAINABILITY")
print("=" * 60)

try:
    import shap  # noqa: PLC0415

    print("SHAP library found. Generating explanations...\n")

    # TreeExplainer is designed for tree-based models like Random Forest
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # shap_values is a list [class_0_values, class_1_values] for classifiers
    # We use class 1 (Approved) values
    if isinstance(shap_values, list):
        sv = shap_values[1]   # SHAP values for "Approved" class
    else:
        sv = shap_values

    # --- Summary plot (all test samples) ---
    shap_summary_path = REPORTS_DIR / "shap_summary_plot.png"
    plt.figure()
    shap.summary_plot(
        sv,
        X_test,
        feature_names=display_names,
        show=False,
        plot_type="bar",
    )
    plt.title("SHAP Feature Importance (Mean |SHAP value|)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(shap_summary_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"SHAP summary plot saved -> {shap_summary_path}")

    # --- Force plot for one applicant (first test sample) ---
    shap.initjs()
    sample_index = 0
    expected_value = (
        explainer.expected_value[1]
        if isinstance(explainer.expected_value, (list, np.ndarray))
        else explainer.expected_value
    )

    force_html_path = REPORTS_DIR / "shap_force_plot_sample0.html"
    force_plot = shap.force_plot(
        expected_value,
        sv[sample_index],
        X_test.iloc[sample_index],
        feature_names=display_names,
    )
    shap.save_html(str(force_html_path), force_plot)
    print(f"SHAP force plot saved  -> {force_html_path}")

    # --- Save SHAP values to CSV ---
    shap_df = pd.DataFrame(sv, columns=display_names)
    shap_csv_path = REPORTS_DIR / "shap_values.csv"
    shap_df.to_csv(shap_csv_path, index=False)
    print(f"SHAP values CSV saved  -> {shap_csv_path}")

    print("\n" + "=" * 60)
    print("WHAT DO SHAP VALUES MEAN? (Beginner Explanation)")
    print("=" * 60)
    print("""
SHAP (SHapley Additive exPlanations) explains WHY the model
approved or rejected a SPECIFIC applicant — not just overall.

For each applicant:
  - A POSITIVE SHAP value  = this feature pushed the model
    TOWARDS approving the loan.
  - A NEGATIVE SHAP value  = this feature pushed the model
    TOWARDS rejecting the loan.
  - A value close to 0     = this feature had little effect
    on this particular applicant's prediction.

Example: If Credit_History has SHAP value +0.35 for someone,
it means their good credit history strongly contributed to
getting their loan approved.

This is useful for:
  - Explaining decisions to applicants ("why was I rejected?")
  - Detecting bias in the model
  - Debugging unexpected predictions
""")

except ImportError:
    print(
        "SHAP is not installed. To enable SHAP explanations, run:\n"
        "    pip install shap\n"
        "Then re-run this script.\n"
        "The feature importance chart and CSV have already been saved."
    )

# ---------------------------------------------------------------------------
# 8. Summary of all saved outputs
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("FILES SAVED TO reports/")
print("=" * 60)
saved_files = [
    ("feature_importance_results.csv", "Full ranked feature importance table"),
    ("feature_importance_chart.png",   "Top 10 bar chart (matplotlib)"),
    ("shap_summary_plot.png",          "SHAP global summary (if shap installed)"),
    ("shap_force_plot_sample0.html",   "SHAP force plot for 1 applicant (if shap installed)"),
    ("shap_values.csv",                "SHAP values for all test rows (if shap installed)"),
]
for filename, description in saved_files:
    path = REPORTS_DIR / filename
    status = "✓ saved" if path.exists() else "— skipped (shap not installed)"
    print(f"  {filename:<40} {status}")
    print(f"    {description}")

print("\nDay 16 complete!")
