# =============================================================================
# Day 6 - Categorical Encoding and Feature Scaling
# Loan Approval Prediction System
# =============================================================================
#
# GOAL: Understand and demonstrate how categorical features are encoded
#       and why feature scaling is or is not needed for this project.
#
# HOW TO RUN:
#   python notebooks/day6_encoding_scaling.py
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"

print("=" * 60)
print("  Day 6 - Categorical Encoding and Feature Scaling")
print("=" * 60)

# ── 1. Load dataset ───────────────────────────────────────────
df = pd.read_csv(DATASET_DIR / "loan_train.csv")
df = df.drop("Loan_ID", axis=1)
print(f"\nDataset loaded: {df.shape}")

# ── 2. Identify column types ──────────────────────────────────
categorical_cols = df.select_dtypes(include="object").columns.drop("Loan_Status").tolist()
numerical_cols   = df.select_dtypes(include="number").columns.tolist()
print(f"\nCategorical columns ({len(categorical_cols)}): {categorical_cols}")
print(f"Numerical columns  ({len(numerical_cols)}): {numerical_cols}")

# ── 3. Encode target variable ─────────────────────────────────
print("\n--- Target Encoding ---")
print("  Loan_Status: Y → 1  (Approved)")
print("  Loan_Status: N → 0  (Rejected)")
df["Loan_Status"] = df["Loan_Status"].map({"Y": 1, "N": 0})
print(f"  Encoded distribution:\n{df['Loan_Status'].value_counts().to_string()}")

# ── 4. Label Encoding (for understanding only) ───────────────
print("\n--- Label Encoding Example (for understanding) ---")
print("  Label Encoding assigns each category an integer: Male=0, Female=1")
print("  Problem: implies ordering (Female > Male) which is wrong.")
print("  We use One-Hot Encoding instead for all categorical features.")

le = LabelEncoder()
gender_filled = df["Gender"].fillna("Male")
gender_encoded = le.fit_transform(gender_filled)
print(f"  Gender classes : {le.classes_}")
print(f"  First 5 encoded: {gender_encoded[:5]}")

# ── 5. One-Hot Encoding (actual method used) ──────────────────
print("\n--- One-Hot Encoding (Method Used in This Project) ---")
print("  Creates a binary column for each category value.")
print("  Example: Property_Area → Rural(0/1), Semiurban(0/1), Urban(0/1)")

sample = df[["Property_Area"]].fillna("Urban").head(5)
ohe = OneHotEncoder(sparse_output=False)
encoded = ohe.fit_transform(sample)
ohe_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(["Property_Area"]))
print(pd.concat([sample.reset_index(drop=True), ohe_df], axis=1).to_string(index=False))

# ── 6. Feature Scaling ────────────────────────────────────────
print("\n--- Feature Scaling ---")
print("  StandardScaler: transforms features to mean=0, std=1")
print("  Used for: Logistic Regression, SVM, Neural Networks")
print("  NOT needed for: Decision Trees, Random Forest, XGBoost")
print("  (tree-based models are scale-invariant)")
print()
print("  This project uses Random Forest as the best model →")
print("  scaling was NOT applied in the final pipeline.")
print("  However, here is a demonstration:")

num_data = df[numerical_cols].fillna(df[numerical_cols].median())
scaler = StandardScaler()
scaled = scaler.fit_transform(num_data)
scaled_df = pd.DataFrame(scaled, columns=numerical_cols)
print("\n  Original numerical stats (first 3 columns):")
print(num_data[numerical_cols[:3]].describe().round(2).to_string())
print("\n  After StandardScaler (mean≈0, std≈1):")
print(scaled_df[numerical_cols[:3]].describe().round(2).to_string())

# ── 7. Final preprocessing pipeline summary ──────────────────
print("\n--- Final Preprocessing Decisions ---")
print("  Categorical encoding : One-Hot Encoding (via sklearn ColumnTransformer)")
print("  Missing values       : SimpleImputer (median for numerical,")
print("                         most_frequent for categorical)")
print("  Feature scaling      : NOT applied (Random Forest is scale-invariant)")
print("  Pipeline saved to    : models/preprocessor.pkl")
print("  Processed data saved : dataset/train_processed.csv")
print("                         dataset/test_processed.csv")
print("\nDay 6 complete. Encoding and scaling decisions confirmed.")
