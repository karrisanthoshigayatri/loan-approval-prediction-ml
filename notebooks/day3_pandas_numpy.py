
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("dataset/loan_train.csv")

# 1. Display applicant income
print("APPLICANT INCOME:")
print(df[["Loan_ID", "ApplicantIncome"]].head())

# 2. Display first 10 records
print("\nFIRST 10 RECORDS:")
print(df.head(10))

# 3. Filter applicants with income above 50000
print("\nHIGH INCOME APPLICANTS:")
high_income = df[df["ApplicantIncome"] > 50000]
print(high_income[["Loan_ID", "ApplicantIncome"]])

# 4. Calculate average income
print("\nAVERAGE APPLICANT INCOME:")
print(df["ApplicantIncome"].mean())

# 5. Find maximum income
print("\nMAXIMUM APPLICANT INCOME:")
print(df["ApplicantIncome"].max())

# 6. Find minimum loan amount
print("\nMINIMUM LOAN AMOUNT:")
print(df["LoanAmount"].min())

# 7. Calculate average loan amount
print("\nAVERAGE LOAN AMOUNT:")
print(df["LoanAmount"].mean())

# 8. Count approved applications
print("\nAPPROVED APPLICATIONS:")
print((df["Loan_Status"] == "Y").sum())

# 9. NumPy operations
print("\nNUMPY EXAMPLE:")
income = np.array([20000, 30000, 40000, 50000])

print("Income:", income)
print("Total income:", np.sum(income))
print("Average income:", np.mean(income))
print("Maximum income:", np.max(income))
