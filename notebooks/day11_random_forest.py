# =============================================================================
# Day 11 — Random Forest Classifier for Loan Approval Prediction
# =============================================================================
# Run from project root:  python notebooks/day11_random_forest.py
# =============================================================================

import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix, roc_auc_score
)

# 1. Load processed datasets
train_df = pd.read_csv("dataset/train_processed.csv")
test_df  = pd.read_csv("dataset/test_processed.csv")

X_train = train_df.drop("Loan_Status", axis=1)
y_train = train_df["Loan_Status"]
X_test  = test_df.drop("Loan_Status", axis=1)
y_test  = test_df["Loan_Status"]

# 2. Train Random Forest (base version, before GridSearchCV tuning)
print("Training Random Forest...")
rf_model = RandomForestClassifier(
    n_estimators=100,     # start with 100 trees
    random_state=42,
    class_weight="balanced"   # handles class imbalance (68% approved / 32% rejected)
)
rf_model.fit(X_train, y_train)

# 3. Predict
y_pred  = rf_model.predict(X_test)
y_proba = rf_model.predict_proba(X_test)[:, 1]

# 4. Evaluate
accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, zero_division=0)
roc_auc   = roc_auc_score(y_test, y_proba)

print(f"\nRandom Forest Results (base — 100 trees)")
print(f"  Accuracy  : {accuracy*100:.2f}%")
print(f"  Precision : {precision*100:.2f}%")
print(f"  Recall    : {recall*100:.2f}%")
print(f"  F1 Score  : {f1*100:.2f}%")
print(f"  ROC-AUC   : {roc_auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 5. Feature importances (top 5)
feat_names   = X_train.columns.tolist()
importances  = rf_model.feature_importances_
top5_idx     = importances.argsort()[::-1][:5]
print("\nTop 5 Feature Importances:")
for i in top5_idx:
    print(f"  {feat_names[i]:<40} {importances[i]:.4f}")

# 6. Save model
joblib.dump(rf_model, "models/random_forest_model.pkl")
print("\nModel saved: models/random_forest_model.pkl")

# Key learning:
# Random Forest = many Decision Trees trained on random subsets of data.
# Each tree votes, and the majority wins. This "wisdom of the crowd" approach
# reduces overfitting dramatically compared to a single tree.
# class_weight='balanced' automatically compensates for the unequal class split.
