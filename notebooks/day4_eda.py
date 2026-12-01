
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dataset/loan_train.csv")

# 1. Loan approval distribution
print("LOAN APPROVAL DISTRIBUTION")
print(df["Loan_Status"].value_counts())

sns.countplot(data=df, x="Loan_Status")

plt.title("Loan Approval Distribution")
plt.xlabel("Loan Status")
plt.ylabel("Number of Applicants")

plt.savefig("reports/loan_status.png")
plt.show()


# 2. Applicant income distribution
plt.figure(figsize=(8, 5))

plt.hist(df["ApplicantIncome"], bins=30)

plt.title("Applicant Income Distribution")
plt.xlabel("Applicant Income")
plt.ylabel("Frequency")

plt.savefig("reports/income_distribution.png")
plt.show()
# 3. Loan Amount Distribution

plt.figure(figsize=(8, 5))

sns.histplot(data=df, x="LoanAmount", bins=30)

plt.title("Loan Amount Distribution")
plt.xlabel("Loan Amount")
plt.ylabel("Frequency")

plt.savefig("reports/loan_amount_distribution.png")
plt.show()
# 4. Credit History vs Loan Status

credit_data = pd.crosstab(
    df["Credit_History"],
    df["Loan_Status"]
)

credit_data.plot(kind="bar")

plt.title("Credit History vs Loan Status")
plt.xlabel("Credit History")
plt.ylabel("Number of Applicants")

plt.xticks(rotation=0)
plt.legend(title="Loan Status")

plt.savefig("reports/credit_history.png")
plt.show()
# 5. Correlation Heatmap

df["Loan_Status_Encoded"] = df["Loan_Status"].map({
    "Y": 1,
    "N": 0
})

numeric_df = df.select_dtypes(include="number")

correlation = numeric_df.corr()

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Loan Dataset Correlation Heatmap")

plt.savefig("reports/correlation_heatmap.png")
plt.show()
