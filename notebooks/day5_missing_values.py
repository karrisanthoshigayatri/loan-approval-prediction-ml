# =============================================================================
# Day 5 - Handle Missing Values and Duplicate Records
# Loan Approval Prediction System
# =============================================================================
#
# GOAL: Identify and fix all missing values and duplicates before training.
#
# HOW TO RUN:
#   python notebooks/day5_missing_values.py
#   (Run from the project root: Loan-Approval-Prediction/)
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("  Day 5 - Missing Values and Duplicate Records")
print("=" * 60)

# ── 1. Load dataset ───────────────────────────────────────────
df = pd.read_csv(DATASET_DIR / "loan_train.csv")
print(f"\nDataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# ── 2. Check for duplicates ───────────────────────────────────
duplicates = df.duplicated().sum()
print(f"\nDuplicate records found: {duplicates}")
if duplicates > 0:
    df = df.drop_duplicates()
    print(f"  Duplicates removed. Remaining rows: {df.shape[0]}")
else:
    print("  No duplicates found — dataset is clean.")

# ── 3. Missing value analysis ─────────────────────────────────
print("\n--- Missing Values Per Column ---")
missing = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
missing_df = pd.DataFrame({
    "Missing Count" : missing,
    "Missing %"     : missing_pct
}).query("`Missing Count` > 0").sort_values("Missing Count", ascending=False)

print(missing_df.to_string())

# ── 4. Visualise missing values ───────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
missing_df["Missing Count"].plot(kind="bar", ax=ax, color="#2563eb", edgecolor="grey")
ax.set_title("Missing Values Per Column", fontsize=13, fontweight="bold")
ax.set_xlabel("Column")
ax.set_ylabel("Missing Count")
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
for bar in ax.patches:
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            str(int(bar.get_height())),
            ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.savefig(REPORTS_DIR / "missing_values.png", dpi=150)
print(f"\nMissing values chart saved → reports/missing_values.png")

# ── 5. Strategy for each column ──────────────────────────────
print("\n--- Imputation Strategy ---")
strategies = {
    "Gender"           : "most_frequent (Male dominates)",
    "Married"          : "most_frequent",
    "Dependents"       : "most_frequent (0 dominates)",
    "Self_Employed"    : "most_frequent (No dominates)",
    "LoanAmount"       : "median (skewed distribution)",
    "Loan_Amount_Term" : "median",
    "Credit_History"   : "most_frequent (1.0 dominates)",
}
for col, strategy in strategies.items():
    count = df[col].isnull().sum() if col in df.columns else 0
    print(f"  {col:<22} missing: {count:<4} → {strategy}")

# ── 6. Apply imputation manually (for understanding) ─────────
df_clean = df.copy()

# Categorical columns — fill with mode
for col in ["Gender", "Married", "Dependents", "Self_Employed"]:
    mode_val = df_clean[col].mode()[0]
    df_clean[col] = df_clean[col].fillna(mode_val)
    print(f"  Filled {col} with mode: '{mode_val}'")

# Numerical columns — fill with median
for col in ["LoanAmount", "Loan_Amount_Term"]:
    median_val = df_clean[col].median()
    df_clean[col] = df_clean[col].fillna(median_val)
    print(f"  Filled {col} with median: {median_val}")

# Credit_History — fill with mode (1.0)
ch_mode = df_clean["Credit_History"].mode()[0]
df_clean["Credit_History"] = df_clean["Credit_History"].fillna(ch_mode)
print(f"  Filled Credit_History with mode: {ch_mode}")

# ── 7. Verify no missing values remain ───────────────────────
remaining = df_clean.isnull().sum().sum()
print(f"\nMissing values after imputation: {remaining}")
assert remaining == 0, "ERROR: Some missing values were not filled!"
print("All missing values handled successfully.")

# ── 8. Summary ────────────────────────────────────────────────
print("\n--- Summary ---")
print(f"  Original rows       : {len(df)}")
print(f"  Duplicate records   : {duplicates}")
print(f"  Columns with NaN    : {len(missing_df)}")
print(f"  Total missing cells : {missing.sum()}")
print(f"  After cleaning      : {df_clean.shape[0]} rows, 0 missing values")
print("\nDay 5 complete. Missing values handled.")
print("Note: In the ML pipeline (day5_preprocessing.py), imputation is")
print("      handled automatically by sklearn's SimpleImputer.")
