
import pandas as pd

# Load the loan dataset
df = pd.read_csv("dataset/loan_train.csv")

# Display first 5 records
print("FIRST 5 RECORDS:")
print(df.head())

# Display dataset dimensions
print("\nDATASET SHAPE:")
print(df.shape)

# Display column names
print("\nCOLUMN NAMES:")
print(df.columns.tolist())

# Display dataset information
print("\nDATASET INFORMATION:")
df.info()

# Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Display numerical columns
print("\nNUMERICAL COLUMNS:")
print(df.select_dtypes(include="number").columns.tolist())

# Display categorical columns
print("\nCATEGORICAL COLUMNS:")
df.select_dtypes(include=["object", "str"]).columns.tolist()

# Display loan approval distribution
print("\nLOAN STATUS DISTRIBUTION:")
print(df["Loan_Status"].value_counts())
