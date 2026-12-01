
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import classification_report

# 1. Load processed datasets
train_df = pd.read_csv("dataset/train_processed.csv")
test_df = pd.read_csv("dataset/test_processed.csv")

# 2. Separate features and target
X_train = train_df.drop("Loan_Status", axis=1)
y_train = train_df["Loan_Status"]

X_test = test_df.drop("Loan_Status", axis=1)
y_test = test_df["Loan_Status"]

# 3. Create Logistic Regression model
model = LogisticRegression(max_iter=1000)

# 4. Train the model
model.fit(X_train, y_train)

print("MODEL TRAINED SUCCESSFULLY!")

# 5. Make predictions
y_pred = model.predict(X_test)

print("\nPREDICTIONS:")
print(y_pred)

# 6. Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY:")
print(accuracy * 100, "%")

# 7. Confusion matrix
print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))

# 8. Classification report
print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred))

# 9. Save trained model
joblib.dump(model, "models/loan_approval_model.pkl")

print("\nMODEL SAVED SUCCESSFULLY!")
