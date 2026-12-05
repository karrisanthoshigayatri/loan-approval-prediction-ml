# =============================================================================
# Loan Approval Prediction System - Streamlit Web Application
# =============================================================================
#
# WHAT THIS FILE DOES (Beginner Explanation):
#   This is the main web application file. When you run it with Streamlit,
#   it opens a webpage in your browser where anyone can fill in their loan
#   application details and instantly see if the loan would be APPROVED or
#   REJECTED — using the trained Random Forest machine learning model.
#
# HOW TO RUN THIS APP:
#   1. Open a terminal in VS Code
#   2. Make sure you are inside the project folder:
#          cd "Loan-Approval-Prediction"
#   3. Activate your virtual environment:
#          .venv\Scripts\activate
#   4. Run the app:
#          streamlit run app.py
#   5. A browser tab will open automatically at http://localhost:8501
#
# =============================================================================

# --- IMPORTS ------------------------------------------------------------------
# streamlit  : builds the webpage (buttons, dropdowns, inputs, etc.)
# pandas     : organises the applicant data into a table row before predicting
# joblib     : loads the saved trained model from disk
# pathlib    : finds file paths that work on any operating system
# numpy      : used for reading the prediction probability number

import streamlit as st   # the web app framework
import pandas as pd      # for creating the input data table
import joblib            # for loading the saved model file
import numpy as np       # for working with the probability array
from pathlib import Path  # for building file paths reliably

# =============================================================================
# STEP 1 — PAGE CONFIGURATION
# This must be the VERY FIRST Streamlit command in the file.
# It sets the browser tab title, icon, and page layout.
# =============================================================================
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="centered",         # centres content on the page
    initial_sidebar_state="collapsed",
)

# =============================================================================
# STEP 2 — LOAD THE TRAINED MODEL
# We use @st.cache_resource so the model is loaded only ONCE when the app
# starts, not every time someone clicks the Predict button. This makes the
# app much faster.
# =============================================================================

@st.cache_resource
def load_model():
    """
    Loads the full ML pipeline saved during Day 21.
    The pipeline contains:
      - preprocessor  : handles missing values + one-hot encoding
      - feature_names : restores column names after encoding
      - classifier    : Random Forest model (300 trees, max_depth=10)
    Returns the pipeline object, or None if the file is not found.
    """
    # Build the path to the model file
    # Path(__file__) = location of this app.py file
    # .parent        = the folder containing app.py (project root)
    model_path = Path(__file__).parent / "models" / "loan_approval_pipeline.pkl"

    if not model_path.exists():
        return None, str(model_path)

    pipeline = joblib.load(model_path)
    return pipeline, None


# Load the model when the app starts
pipeline, load_error = load_model()

# =============================================================================
# STEP 3 — APP HEADER
# =============================================================================

# App title with emoji
st.title("🏦 Loan Approval Prediction System")

# Subtitle
st.markdown(
    "### Powered by Machine Learning (Random Forest · 82.83% accuracy)"
)

# Horizontal divider line
st.divider()

# Short project introduction
st.markdown(
    """
    **Welcome!** Fill in the applicant details below and click
    **Predict Loan Approval** to instantly find out whether the loan
    application would be **✅ Approved** or **❌ Rejected**.

    > 📌 This system uses a Random Forest model trained on real loan data.
    > It considers credit history, income, loan amount, and other factors
    > to make its prediction.
    """
)

st.divider()

# =============================================================================
# STEP 4 — SHOW AN ERROR IF THE MODEL FILE IS MISSING
# This protects the user from a confusing crash and gives clear instructions.
# =============================================================================
if pipeline is None:
    st.error(
        f"❌ **Model file not found.**\n\n"
        f"Expected location: `{load_error}`\n\n"
        "Please make sure `models/loan_approval_pipeline.pkl` exists in the "
        "project folder. Run `notebooks/day21_ml_pipeline.py` first to "
        "generate it."
    )
    st.stop()   # stop rendering the rest of the page

# =============================================================================
# STEP 5 — INPUT FORM
# We use st.form so ALL inputs are submitted together when the button is
# clicked. This avoids the page re-running every time a dropdown changes.
#
# The input fields exactly match the 11 raw features the pipeline expects:
#   Gender, Married, Dependents, Education, Self_Employed,
#   ApplicantIncome, CoapplicantIncome, LoanAmount,
#   Loan_Amount_Term, Credit_History, Property_Area
# =============================================================================

st.subheader("📋 Applicant Details")
st.markdown("*Please fill in all fields before clicking Predict.*")

with st.form(key="loan_form"):

    # --- Row 1: Personal Information ---
    st.markdown("#### 👤 Personal Information")

    col1, col2 = st.columns(2)   # two side-by-side columns

    with col1:
        # GENDER
        # selectbox = dropdown menu
        gender = st.selectbox(
            label="Gender",
            options=["Male", "Female"],
            help="Select the applicant's gender."
        )

        # EDUCATION
        education = st.selectbox(
            label="Education",
            options=["Graduate", "Not Graduate"],
            help="Highest education level of the applicant."
        )

        # DEPENDENTS
        # Number of family members who depend on the applicant financially
        dependents = st.selectbox(
            label="Dependents",
            options=["0", "1", "2", "3+"],
            help="Number of people financially dependent on the applicant."
        )

    with col2:
        # MARRIED
        married = st.selectbox(
            label="Married",
            options=["Yes", "No"],
            help="Marital status of the applicant."
        )

        # SELF EMPLOYED
        self_employed = st.selectbox(
            label="Self Employed",
            options=["No", "Yes"],
            help="Is the applicant self-employed?"
        )

        # PROPERTY AREA
        # Where the property being purchased is located
        property_area = st.selectbox(
            label="Property Area",
            options=["Urban", "Semiurban", "Rural"],
            help=(
                "Urban = city centre  |  "
                "Semiurban = outskirts  |  "
                "Rural = countryside"
            )
        )

    st.markdown("---")

    # --- Row 2: Financial Information ---
    st.markdown("#### 💰 Financial Information")

    col3, col4 = st.columns(2)

    with col3:
        # APPLICANT INCOME (monthly, in rupees)
        # min_value ensures negative numbers are blocked
        applicant_income = st.number_input(
            label="Applicant Income (₹ per month)",
            min_value=0,
            max_value=1_000_000,
            value=5000,
            step=500,
            help=(
                "Monthly income of the main applicant in rupees. "
                "Typical range: ₹1,000 – ₹1,00,000."
            )
        )

        # LOAN AMOUNT (in thousands of rupees)
        loan_amount = st.number_input(
            label="Loan Amount (₹ thousands)",
            min_value=1,
            max_value=10_000,
            value=150,
            step=10,
            help=(
                "Total loan amount requested, in thousands of rupees. "
                "Example: enter 150 for ₹1,50,000."
            )
        )

        # CREDIT HISTORY
        # 1.0 = applicant has cleared past debts (good credit)
        # 0.0 = applicant has NOT cleared past debts (bad credit)
        credit_history = st.selectbox(
            label="Credit History",
            options=[1.0, 0.0],
            format_func=lambda x: "✅ Has cleared debts (1.0)" if x == 1.0
                                   else "❌ Has NOT cleared debts (0.0)",
            help=(
                "Credit History = 1.0 means the applicant has a good "
                "repayment record. This is the MOST important feature."
            )
        )

    with col4:
        # CO-APPLICANT INCOME (monthly, in rupees)
        # Can be 0 if applying alone
        coapplicant_income = st.number_input(
            label="Co-Applicant Income (₹ per month)",
            min_value=0,
            max_value=500_000,
            value=0,
            step=500,
            help=(
                "Monthly income of the co-applicant (e.g. spouse). "
                "Enter 0 if applying alone."
            )
        )

        # LOAN AMOUNT TERM (in months)
        loan_amount_term = st.selectbox(
            label="Loan Amount Term (months)",
            options=[360, 180, 480, 300, 240, 120, 84, 60, 36, 12],
            help=(
                "Repayment period in months. "
                "360 months = 30 years (most common)."
            )
        )

    st.markdown("---")

    # --- SUBMIT BUTTON ---
    # This is the button the user clicks to get the prediction.
    # form_submit_button returns True when clicked.
    submitted = st.form_submit_button(
        label="🔍 Predict Loan Approval",
        use_container_width=True,   # button spans the full width
        type="primary",             # blue filled button
    )

# =============================================================================
# STEP 6 — INPUT VALIDATION
# Before we pass data to the model, we check that the numbers make sense.
# If something looks wrong, we show a warning and stop — no prediction.
# =============================================================================

if submitted:

    errors = []   # collect all problems, then show them all at once

    if applicant_income == 0 and coapplicant_income == 0:
        errors.append(
            "⚠️ Both Applicant Income and Co-Applicant Income are ₹0. "
            "At least one must be greater than zero."
        )

    if loan_amount <= 0:
        errors.append("⚠️ Loan Amount must be greater than 0.")

    if errors:
        for msg in errors:
            st.warning(msg)
        st.stop()

    # =========================================================================
    # STEP 7 — BUILD THE INPUT DATAFRAME
    # The pipeline expects a pandas DataFrame with EXACTLY these column names
    # in this exact order (confirmed from day21_pipeline_info.json).
    # =========================================================================

    input_data = pd.DataFrame(
        [{
            "Gender"            : gender,
            "Married"           : married,
            "Dependents"        : dependents,
            "Education"         : education,
            "Self_Employed"     : self_employed,
            "ApplicantIncome"   : float(applicant_income),
            "CoapplicantIncome" : float(coapplicant_income),
            "LoanAmount"        : float(loan_amount),
            "Loan_Amount_Term"  : float(loan_amount_term),
            "Credit_History"    : float(credit_history),
            "Property_Area"     : property_area,
        }]
    )

    # =========================================================================
    # STEP 8 — MAKE THE PREDICTION
    # pipeline.predict()       → returns 0 (Rejected) or 1 (Approved)
    # pipeline.predict_proba() → returns probability for each class
    #                            [[prob_rejected, prob_approved]]
    # =========================================================================

    try:
        prediction     = pipeline.predict(input_data)[0]          # 0 or 1
        probabilities  = pipeline.predict_proba(input_data)[0]    # [p0, p1]
        prob_approved  = probabilities[1]                          # P(Approved)
        prob_rejected  = probabilities[0]                          # P(Rejected)

    except Exception as e:
        st.error(
            f"❌ Prediction failed. The model raised an error:\n\n`{e}`\n\n"
            "Please check that the model file is valid and re-run "
            "`notebooks/day21_ml_pipeline.py` if needed."
        )
        st.stop()

    # =========================================================================
    # STEP 9 — DISPLAY THE RESULT
    # =========================================================================

    st.divider()
    st.subheader("📊 Prediction Result")

    if prediction == 1:
        # --- APPROVED ---
        st.success("## ✅ Loan APPROVED")
        st.markdown(
            "The model predicts that this applicant **qualifies** for the loan "
            "based on the provided details."
        )
    else:
        # --- REJECTED ---
        st.error("## ❌ Loan REJECTED")
        st.markdown(
            "The model predicts that this applicant **does not qualify** for "
            "the loan based on the provided details."
        )

    # =========================================================================
    # STEP 10 — DISPLAY PREDICTION PROBABILITIES
    # The probability tells us HOW CONFIDENT the model is.
    # 95% approved = very confident. 55% approved = not very sure.
    # =========================================================================

    st.markdown("#### 📈 Prediction Confidence")

    col_a, col_b = st.columns(2)

    with col_a:
        st.metric(
            label="✅ Probability of Approval",
            value=f"{prob_approved * 100:.1f}%",
        )

    with col_b:
        st.metric(
            label="❌ Probability of Rejection",
            value=f"{prob_rejected * 100:.1f}%",
        )

    # Progress bar — visual representation of approval probability
    st.markdown("**Approval probability bar:**")
    st.progress(
        float(prob_approved),
        text=f"{prob_approved * 100:.1f}% chance of approval"
    )

    # Confidence interpretation
    if prob_approved >= 0.80:
        confidence_msg = "🟢 **High confidence** — the model is very sure about this approval."
    elif prob_approved >= 0.60:
        confidence_msg = "🟡 **Medium confidence** — the model leans towards approval but is not certain."
    elif prob_approved >= 0.40:
        confidence_msg = "🟠 **Low confidence** — the prediction is borderline. Small changes could flip it."
    else:
        confidence_msg = "🔴 **High confidence** — the model is very sure about this rejection."

    st.info(confidence_msg)

    # =========================================================================
    # STEP 11 — SHOW APPLICANT SUMMARY TABLE
    # Shows the user exactly what data was sent to the model,
    # so they can verify no input was misread.
    # =========================================================================

    st.markdown("#### 📋 Applicant Summary (data sent to the model)")

    summary_df = pd.DataFrame({
        "Field"  : [
            "Gender", "Married", "Dependents", "Education",
            "Self Employed", "Property Area",
            "Applicant Income", "Co-Applicant Income",
            "Loan Amount", "Loan Term", "Credit History"
        ],
        "Value"  : [
            gender, married, dependents, education,
            self_employed, property_area,
            f"₹{applicant_income:,}/month",
            f"₹{coapplicant_income:,}/month",
            f"₹{loan_amount * 1000:,}",
            f"{loan_amount_term} months",
            "Good (1.0)" if credit_history == 1.0 else "Poor (0.0)"
        ]
    })

    st.dataframe(summary_df, use_container_width=True, hide_index=True)

# =============================================================================
# STEP 12 — FOOTER
# =============================================================================

st.divider()
st.markdown(
    """
    <div style='text-align: center; color: grey; font-size: 13px;'>
        Loan Approval Prediction System &nbsp;|&nbsp;
        Random Forest Classifier &nbsp;|&nbsp;
        Best Accuracy: 82.83% &nbsp;|&nbsp;
        Built with Streamlit 🎈
    </div>
    """,
    unsafe_allow_html=True,
)
