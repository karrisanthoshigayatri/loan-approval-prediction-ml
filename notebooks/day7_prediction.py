
import pandas as pd
import joblib
import os

# 1. Load trained model
model = joblib.load("models/loan_approval_model.pkl")

# 2. Load preprocessing object
preprocessor = joblib.load("models/preprocessor.pkl")

print("MODEL AND PREPROCESSOR LOADED SUCCESSFULLY!")

# 3. Create multiple applicant records
applicants = pd.DataFrame([
    {
        "Gender": "Male",
        "Married": "Yes",
        "Dependents": "0",
        "Education": "Graduate",
        "Self_Employed": "No",
        "ApplicantIncome": 5000,
        "CoapplicantIncome": 0,
        "LoanAmount": 150,
        "Loan_Amount_Term": 360,
        "Credit_History": 1,
        "Property_Area": "Urban"
    },
    {
        "Gender": "Female",
        "Married": "No",
        "Dependents": "1",
        "Education": "Not Graduate",
        "Self_Employed": "No",
        "ApplicantIncome": 2500,
        "CoapplicantIncome": 1000,
        "LoanAmount": 100,
        "Loan_Amount_Term": 360,
        "Credit_History": 0,
        "Property_Area": "Rural"
    },
    {
        "Gender": "Male",
        "Married": "Yes",
        "Dependents": "2",
        "Education": "Graduate",
        "Self_Employed": "Yes",
        "ApplicantIncome": 8000,
        "CoapplicantIncome": 2000,
        "LoanAmount": 200,
        "Loan_Amount_Term": 360,
        "Credit_History": 1,
        "Property_Area": "Semiurban"
    }
])

# 4. Preprocess applicant data
processed_data = preprocessor.transform(applicants)

# 5. Generate predictions
predictions = model.predict(processed_data)

# 6. Convert predictions into readable results
applicants["Predicted_Loan_Status"] = [
    "Approved" if prediction == 1 else "Rejected"
    for prediction in predictions
]

# 7. Display prediction results
print("\nLOAN PREDICTION RESULTS:")
print(applicants[["Predicted_Loan_Status"]])

# 8. Create reports folder
os.makedirs("reports", exist_ok=True)

# 9. Save prediction results
applicants.to_csv(
    "reports/loan_prediction_results.csv",
    index=False
)

print("\nPREDICTIONS SAVED SUCCESSFULLY!")
print("File: reports/loan_prediction_results.csv")
