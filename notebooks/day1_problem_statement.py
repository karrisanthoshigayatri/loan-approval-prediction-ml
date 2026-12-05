# =============================================================================
# Day 1 - Problem Statement and Project Objectives
# Loan Approval Prediction System
# =============================================================================
#
# PROBLEM STATEMENT:
#   Banks receive thousands of loan applications every day.
#   Reviewing each application manually is slow, inconsistent and expensive.
#   We need a Machine Learning model that automatically predicts whether a
#   loan application should be APPROVED or REJECTED based on applicant details.
#
# PROJECT GOAL:
#   Given an applicant's personal and financial details,
#   predict: Loan_Status = Y (Approved) or N (Rejected)
#
# =============================================================================

print("=" * 60)
print("  LOAN APPROVAL PREDICTION SYSTEM")
print("  Day 1 - Problem Statement and Project Objectives")
print("=" * 60)

print("""
PROBLEM STATEMENT:
------------------
Banks manually review thousands of loan applications.
This process is:
  - Time consuming
  - Inconsistent across reviewers
  - Expensive for the institution

A Machine Learning model can automate this by learning patterns
from historical approved and rejected applications.

PROJECT OBJECTIVES:
-------------------
1. Understand and explore the loan dataset
2. Handle missing values and prepare data for ML
3. Train multiple classification algorithms
4. Compare models and select the best one
5. Evaluate using accuracy, precision, recall, F1-score
6. Explain predictions using feature importance
7. Build a Streamlit web application for predictions
8. Test and document the complete system

TARGET VARIABLE:
----------------
  Loan_Status = Y  →  Loan APPROVED
  Loan_Status = N  →  Loan REJECTED

INPUT FEATURES (11 total):
--------------------------
  Personal : Gender, Married, Dependents, Education, Self_Employed
  Financial : ApplicantIncome, CoapplicantIncome, LoanAmount,
              Loan_Amount_Term, Credit_History
  Location  : Property_Area

ALGORITHMS TO BE USED:
-----------------------
  1. Logistic Regression  (baseline linear model)
  2. Decision Tree        (interpretable tree model)
  3. Random Forest        (ensemble of decision trees)
  4. XGBoost              (gradient boosting)

SUCCESS CRITERIA:
-----------------
  - Model accuracy > 75%
  - ROC-AUC score > 0.75
  - Working Streamlit application
  - Complete test suite
""")

print("Day 1 complete. Project objectives understood.")
print("Next step: Day 2 - Download and load the dataset.")
