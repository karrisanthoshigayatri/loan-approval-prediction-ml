
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

# 1. Load dataset
df = pd.read_csv("dataset/loan_train.csv")

print("ORIGINAL DATASET SHAPE:")
print(df.shape)

# 2. Remove unnecessary Loan_ID column
df = df.drop("Loan_ID", axis=1)

# 3. Separate features and target
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"].map({"Y": 1, "N": 0})

# 4. Identify numerical and categorical columns
numerical_columns = X.select_dtypes(include="number").columns
categorical_columns = X.select_dtypes(include="object").columns

print("\nNUMERICAL COLUMNS:")
print(numerical_columns.tolist())

print("\nCATEGORICAL COLUMNS:")
print(categorical_columns.tolist())

# 5. Create preprocessing pipelines
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore",
                              sparse_output=False))
])

# 6. Combine both pipelines
preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_columns),
    ("cat", categorical_pipeline, categorical_columns)
])

# 7. Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 8. Fit preprocessing only on training data
X_train_processed = pd.DataFrame(
    preprocessor.fit_transform(X_train),
    columns=preprocessor.get_feature_names_out()
)

X_test_processed = pd.DataFrame(
    preprocessor.transform(X_test),
    columns=preprocessor.get_feature_names_out()
)

# 9. Add target column
X_train_processed["Loan_Status"] = y_train.reset_index(drop=True)
X_test_processed["Loan_Status"] = y_test.reset_index(drop=True)

# 10. Save processed datasets
X_train_processed.to_csv(
    "dataset/train_processed.csv", index=False
)

X_test_processed.to_csv(
    "dataset/test_processed.csv", index=False
)

# 11. Save preprocessing object
joblib.dump(preprocessor, "models/preprocessor.pkl")

print("\nPREPROCESSING COMPLETED SUCCESSFULLY!")
print("Training data shape:", X_train_processed.shape)
print("Testing data shape:", X_test_processed.shape)
print("\nMissing values in training data:")
print(X_train_processed.isnull().sum().sum())

print("\nMissing values in testing data:")
print(X_test_processed.isnull().sum().sum())
