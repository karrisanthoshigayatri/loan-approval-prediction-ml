# =============================================================================
# Loan Approval Prediction System  —  Professional Streamlit Dashboard
# =============================================================================
# HOW TO RUN:
#   python -m streamlit run app.py
# =============================================================================

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ---- global ---- */
[data-testid="stAppViewContainer"] {background: #f0f4f8;}
[data-testid="stSidebar"]          {background: #1a2b4a;}
[data-testid="stSidebar"] * {color: #e8edf5 !important;}

/* ---- sidebar nav buttons ---- */
.nav-btn {
    display: block; width: 100%; padding: 10px 16px; margin: 4px 0;
    background: rgba(255,255,255,0.08); border: none; border-radius: 8px;
    color: #e8edf5 !important; font-size: 15px; text-align: left;
    cursor: pointer; transition: background 0.2s;
}
.nav-btn:hover {background: rgba(255,255,255,0.18);}

/* ---- cards ---- */
.card {
    background: #ffffff; border-radius: 14px;
    padding: 24px 28px; margin-bottom: 18px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.07);
}
.card-blue  {border-left: 5px solid #2563eb;}
.card-green {border-left: 5px solid #16a34a;}
.card-red   {border-left: 5px solid #dc2626;}
.card-gold  {border-left: 5px solid #d97706;}

/* ---- result banners ---- */
.result-approved {
    background: linear-gradient(135deg,#16a34a,#15803d);
    color:#fff; border-radius:14px; padding:28px 32px;
    text-align:center; margin:12px 0;
    box-shadow: 0 4px 18px rgba(22,163,74,0.35);
}
.result-rejected {
    background: linear-gradient(135deg,#dc2626,#b91c1c);
    color:#fff; border-radius:14px; padding:28px 32px;
    text-align:center; margin:12px 0;
    box-shadow: 0 4px 18px rgba(220,38,38,0.35);
}
.result-approved h1, .result-rejected h1 {
    font-size:2.4rem; font-weight:800; margin:0 0 6px 0; color:#fff;
}
.result-approved p, .result-rejected p {
    font-size:1.05rem; margin:0; opacity:0.92; color:#fff;
}

/* ---- metric tiles ---- */
.metric-tile {
    background:#fff; border-radius:12px; padding:18px 20px;
    text-align:center; box-shadow:0 2px 8px rgba(0,0,0,0.06);
}
.metric-tile .val {font-size:1.9rem; font-weight:700; color:#1e3a5f;}
.metric-tile .lbl {font-size:0.82rem; color:#64748b; margin-top:2px;}

/* ---- section headings ---- */
.sec-head {
    font-size:1.15rem; font-weight:700; color:#1e3a5f;
    padding-bottom:6px; border-bottom:2px solid #e2e8f0; margin-bottom:14px;
}

/* ---- probability bar labels ---- */
.prob-row {display:flex; justify-content:space-between; margin-bottom:4px;}
.prob-label {font-size:0.9rem; color:#374151; font-weight:600;}
.prob-pct   {font-size:0.9rem; color:#374151;}

/* ---- performance table ---- */
.perf-table th {background:#1a2b4a !important; color:#fff !important;}
</style>
""", unsafe_allow_html=True)


# ── Model loader ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_pipeline():
    path = Path(__file__).parent / "models" / "loan_approval_pipeline.pkl"
    if not path.exists():
        return None, str(path)
    try:
        return joblib.load(path), None
    except Exception as exc:
        return None, str(exc)


pipeline, load_error = load_pipeline()


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:20px 0 10px 0;'>
        <div style='font-size:3rem;'>🏦</div>
        <div style='font-size:1.2rem; font-weight:700; color:#e8edf5;
                    margin-top:6px;'>Loan Approval</div>
        <div style='font-size:0.82rem; color:#94a3b8;'>Prediction System</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color:rgba(255,255,255,0.15); margin:10px 0 16px 0;'>",
                unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        options=["🔍  Predict", "📊  Model Performance", "ℹ️  About"],
        label_visibility="collapsed",
    )

    st.markdown("<hr style='border-color:rgba(255,255,255,0.15); margin:16px 0 14px 0;'>",
                unsafe_allow_html=True)

    # Quick stats in sidebar
    st.markdown("<div style='font-size:0.78rem; color:#94a3b8; text-transform:uppercase; "
                "letter-spacing:1px; margin-bottom:10px;'>Model Info</div>",
                unsafe_allow_html=True)

    for label, value in [
        ("Algorithm",   "Random Forest"),
        ("Trees",       "300"),
        ("Max Depth",   "10"),
        ("Accuracy",    "81.30%"),
        ("Features",    "11 inputs → 20"),
    ]:
        st.markdown(f"""
        <div style='display:flex; justify-content:space-between;
                    padding:5px 0; border-bottom:1px solid rgba(255,255,255,0.07);'>
            <span style='font-size:0.83rem; color:#94a3b8;'>{label}</span>
            <span style='font-size:0.83rem; font-weight:600; color:#e2e8f0;'>{value}</span>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div style='margin-top:24px; font-size:0.75rem; color:#64748b; "
                "text-align:center;'>Built with Streamlit 🎈</div>",
                unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGES
# ═══════════════════════════════════════════════════════════════════════════════

# ── Error guard ───────────────────────────────────────────────────────────────
if pipeline is None:
    st.error(f"❌ **Model not found:** `{load_error}`\n\n"
             "Run `notebooks/day21_ml_pipeline.py` to generate the model file.")
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1 — PREDICT
# ─────────────────────────────────────────────────────────────────────────────
if "🔍" in page:

    # Header
    st.markdown("""
    <div style='background:linear-gradient(135deg,#1a2b4a,#2563eb);
                border-radius:16px; padding:28px 32px; margin-bottom:24px;
                box-shadow:0 4px 20px rgba(37,99,235,0.3);'>
        <h1 style='color:#fff; margin:0; font-size:2rem;'>
            🏦 Loan Approval Prediction
        </h1>
        <p style='color:#93c5fd; margin:8px 0 0 0; font-size:1rem;'>
            Fill in the applicant details below and click <strong>Predict</strong>
            to get an instant decision powered by Machine Learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Input form ────────────────────────────────────────────────────────────
    with st.form("loan_form"):

        # ── Section 1: Personal Information ──────────────────────────────────
        st.markdown('<div class="card card-blue">', unsafe_allow_html=True)
        st.markdown('<div class="sec-head">👤 Personal Information</div>',
                    unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            gender = st.selectbox("Gender", ["Male", "Female"],
                                  help="Applicant's gender")
        with c2:
            married = st.selectbox("Marital Status", ["Yes", "No"],
                                   help="Is the applicant married?")
        with c3:
            dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"],
                                      help="Number of financial dependents")

        c4, c5 = st.columns(2)
        with c4:
            education = st.selectbox("Education", ["Graduate", "Not Graduate"],
                                     help="Highest education level")
        with c5:
            self_employed = st.selectbox("Self Employed", ["No", "Yes"],
                                         help="Is the applicant self-employed?")
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Section 2: Financial Information ─────────────────────────────────
        st.markdown('<div class="card card-gold">', unsafe_allow_html=True)
        st.markdown('<div class="sec-head">💰 Financial Information</div>',
                    unsafe_allow_html=True)

        f1, f2 = st.columns(2)
        with f1:
            applicant_income = st.number_input(
                "Applicant Income (₹/month)",
                min_value=0, max_value=1_000_000, value=5000, step=500,
                help="Monthly income of the main applicant")
        with f2:
            coapplicant_income = st.number_input(
                "Co-Applicant Income (₹/month)",
                min_value=0, max_value=500_000, value=0, step=500,
                help="Monthly income of co-applicant. Enter 0 if none.")

        f3, f4, f5 = st.columns(3)
        with f3:
            loan_amount = st.number_input(
                "Loan Amount (₹ thousands)",
                min_value=1, max_value=10_000, value=150, step=10,
                help="Total loan requested in thousands. 150 = ₹1,50,000")
        with f4:
            loan_amount_term = st.selectbox(
                "Loan Term (months)",
                [360, 180, 480, 300, 240, 120, 84, 60, 36, 12],
                help="Repayment period. 360 = 30 years")
        with f5:
            credit_history = st.selectbox(
                "Credit History",
                [1.0, 0.0],
                format_func=lambda x: "✅ Good (cleared debts)" if x == 1.0
                                       else "❌ Poor (pending debts)",
                help="Most important feature — has the applicant cleared past debts?")
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Section 3: Property Information ──────────────────────────────────
        st.markdown('<div class="card card-blue">', unsafe_allow_html=True)
        st.markdown('<div class="sec-head">🏠 Property Information</div>',
                    unsafe_allow_html=True)

        p1, p2, p3 = st.columns(3)
        with p1:
            st.markdown("""
            <div style='background:#eff6ff; border-radius:10px; padding:14px 16px;
                        border:2px solid #bfdbfe; text-align:center;'>
                <div style='font-size:1.8rem;'>🏙️</div>
                <div style='font-weight:700; color:#1e3a5f; font-size:0.95rem;'>Urban</div>
                <div style='font-size:0.78rem; color:#64748b;'>City centre</div>
            </div>""", unsafe_allow_html=True)
        with p2:
            st.markdown("""
            <div style='background:#fefce8; border-radius:10px; padding:14px 16px;
                        border:2px solid #fde68a; text-align:center;'>
                <div style='font-size:1.8rem;'>🏘️</div>
                <div style='font-weight:700; color:#1e3a5f; font-size:0.95rem;'>Semiurban</div>
                <div style='font-size:0.78rem; color:#64748b;'>City outskirts</div>
            </div>""", unsafe_allow_html=True)
        with p3:
            st.markdown("""
            <div style='background:#f0fdf4; border-radius:10px; padding:14px 16px;
                        border:2px solid #bbf7d0; text-align:center;'>
                <div style='font-size:1.8rem;'>🌾</div>
                <div style='font-weight:700; color:#1e3a5f; font-size:0.95rem;'>Rural</div>
                <div style='font-size:0.78rem; color:#64748b;'>Countryside</div>
            </div>""", unsafe_allow_html=True)

        property_area = st.selectbox(
            "Select Property Area",
            ["Urban", "Semiurban", "Rural"],
            help="Location of the property being purchased")
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Submit button ─────────────────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.form_submit_button(
            "🔍  Predict Loan Approval",
            use_container_width=True,
            type="primary",
        )

    # ── Validation & Prediction ───────────────────────────────────────────────
    if submitted:
        errors = []
        if applicant_income == 0 and coapplicant_income == 0:
            errors.append("Both incomes are ₹0 — at least one must be greater than zero.")
        if loan_amount <= 0:
            errors.append("Loan Amount must be greater than 0.")

        if errors:
            for e in errors:
                st.warning(f"⚠️ {e}")
            st.stop()

        # Build input DataFrame — column order must match pipeline exactly
        input_df = pd.DataFrame([{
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
        }])

        try:
            prediction    = pipeline.predict(input_df)[0]
            probabilities = pipeline.predict_proba(input_df)[0]
            prob_approved = float(probabilities[1])
            prob_rejected = float(probabilities[0])
        except Exception as exc:
            st.error(f"❌ Prediction error: `{exc}`")
            st.stop()

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("---")

        # ── Result banner ─────────────────────────────────────────────────────
        if prediction == 1:
            st.markdown(f"""
            <div class='result-approved'>
                <h1>✅ Loan APPROVED</h1>
                <p>Congratulations! Based on the provided details, this application
                   qualifies for the loan.</p>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class='result-rejected'>
                <h1>❌ Loan REJECTED</h1>
                <p>Based on the provided details, this application does not qualify
                   for the loan at this time.</p>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Probability & confidence columns ──────────────────────────────────
        left, right = st.columns([3, 2])

        with left:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="sec-head">📈 Prediction Confidence</div>',
                        unsafe_allow_html=True)

            # Approval bar
            st.markdown(f"""
            <div class='prob-row'>
                <span class='prob-label'>✅ Approval Probability</span>
                <span class='prob-pct'>{prob_approved*100:.1f}%</span>
            </div>""", unsafe_allow_html=True)
            st.progress(prob_approved)

            st.markdown("<br>", unsafe_allow_html=True)

            # Rejection bar
            st.markdown(f"""
            <div class='prob-row'>
                <span class='prob-label'>❌ Rejection Probability</span>
                <span class='prob-pct'>{prob_rejected*100:.1f}%</span>
            </div>""", unsafe_allow_html=True)
            st.progress(prob_rejected)

            st.markdown("<br>", unsafe_allow_html=True)

            # Confidence message
            if prob_approved >= 0.80:
                msg = "🟢 **High confidence** — the model is very sure about this approval."
                bg  = "#dcfce7"
            elif prob_approved >= 0.60:
                msg = "🟡 **Medium confidence** — leans towards approval."
                bg  = "#fef9c3"
            elif prob_approved >= 0.40:
                msg = "🟠 **Borderline** — small changes could flip the decision."
                bg  = "#ffedd5"
            else:
                msg = "🔴 **High confidence** — the model is very sure about this rejection."
                bg  = "#fee2e2"

            st.markdown(f"""
            <div style='background:{bg}; border-radius:10px; padding:12px 16px;'>
                {msg}
            </div>""", unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with right:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="sec-head">📋 Application Summary</div>',
                        unsafe_allow_html=True)

            summary_rows = [
                ("Gender",          gender),
                ("Married",         married),
                ("Dependents",      dependents),
                ("Education",       education),
                ("Self Employed",   self_employed),
                ("Property Area",   property_area),
                ("Credit History",  "Good ✅" if credit_history == 1.0 else "Poor ❌"),
                ("App. Income",     f"₹{applicant_income:,}"),
                ("Co-App. Income",  f"₹{coapplicant_income:,}"),
                ("Loan Amount",     f"₹{loan_amount*1000:,}"),
                ("Loan Term",       f"{loan_amount_term} months"),
            ]
            for field, value in summary_rows:
                st.markdown(f"""
                <div style='display:flex; justify-content:space-between;
                            padding:5px 0;
                            border-bottom:1px solid #f1f5f9; font-size:0.85rem;'>
                    <span style='color:#64748b;'>{field}</span>
                    <span style='font-weight:600; color:#1e3a5f;'>{value}</span>
                </div>""", unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2 — MODEL PERFORMANCE
# ─────────────────────────────────────────────────────────────────────────────
elif "📊" in page:

    st.markdown("""
    <div style='background:linear-gradient(135deg,#1a2b4a,#2563eb);
                border-radius:16px; padding:28px 32px; margin-bottom:24px;'>
        <h1 style='color:#fff; margin:0; font-size:2rem;'>📊 Model Performance</h1>
        <p style='color:#93c5fd; margin:8px 0 0 0;'>
            Comparison of all trained models and key evaluation metrics.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Top metric tiles ──────────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    tiles = [
        ("81.30%", "Best Accuracy",   "#2563eb"),
        ("88.11%", "Best F1 Score",   "#16a34a"),
        ("92.65%", "Best Recall",     "#d97706"),
        ("84.00%", "Best Precision",  "#7c3aed"),
    ]
    for col, (val, lbl, color) in zip([m1, m2, m3, m4], tiles):
        with col:
            st.markdown(f"""
            <div class='metric-tile' style='border-top:4px solid {color};'>
                <div class='val' style='color:{color};'>{val}</div>
                <div class='lbl'>{lbl}</div>
                <div style='font-size:0.72rem; color:#94a3b8;'>Random Forest</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Model comparison table ────────────────────────────────────────────────
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="sec-head">🤖 All Models Comparison</div>',
                unsafe_allow_html=True)

    comparison_data = {
        "Model"          : ["Logistic Regression", "Decision Tree",
                             "Random Forest ⭐", "XGBoost"],
        "Accuracy"       : ["79.80%", "74.75%", "81.30%", "79.80%"],
        "Precision"      : ["77.91%", "76.54%", "84.00%", "78.57%"],
        "Recall"         : ["98.53%", "91.18%", "92.65%", "97.06%"],
        "F1 Score"       : ["87.01%", "83.22%", "88.11%", "86.84%"],
        "Macro F1"       : ["70.78%", "66.10%", "78.60%", "71.68%"],
        "Best Model"     : ["", "", "✅ Selected", ""],
    }
    df_comp = pd.DataFrame(comparison_data)
    st.dataframe(
        df_comp,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Best Model": st.column_config.TextColumn("Best Model", width="small"),
        }
    )
    st.markdown("*⭐ Random Forest selected as best model by GridSearchCV*",
                unsafe_allow_html=False)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Feature importance ────────────────────────────────────────────────────
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="sec-head">🎯 Top 10 Feature Importances</div>',
                unsafe_allow_html=True)

    feat_data = {
        "Feature"   : ["Credit History", "Loan Amount", "Property: Semiurban",
                        "Applicant Income", "Co-Applicant Income",
                        "Property: Rural", "Married (No)", "Education: Not Grad",
                        "Married (Yes)", "Education: Graduate"],
        "Importance": [9.80, 4.16, 3.95, 3.62, 3.21,
                       1.97, 1.89, 1.76, 1.61, 1.55],
    }
    df_feat = pd.DataFrame(feat_data)
    st.bar_chart(df_feat.set_index("Feature"), height=320)

    st.markdown("""
    > 📌 **Credit History** is the single most important feature (9.80%).
    > Good repayment history strongly increases approval chances.
    """)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Confusion matrix summary ──────────────────────────────────────────────
    left2, right2 = st.columns(2)
    with left2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="sec-head">🧮 Confusion Matrix (Test Set)</div>',
                    unsafe_allow_html=True)
        cm_data = pd.DataFrame(
            {"Predicted Approved": [63, 5], "Predicted Rejected": [16, 15]},
            index=["Actual Approved", "Actual Rejected"]
        )
        st.dataframe(cm_data, use_container_width=True)
        st.caption("Test set: 99 samples (80/20 split, random_state=42)")
        st.markdown('</div>', unsafe_allow_html=True)

    with right2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="sec-head">⚙️ Model Configuration</div>',
                    unsafe_allow_html=True)
        config_items = [
            ("Algorithm",        "Random Forest Classifier"),
            ("n_estimators",     "300 trees"),
            ("max_depth",        "10"),
            ("class_weight",     "balanced"),
            ("criterion",        "gini"),
            ("max_features",     "sqrt"),
            ("Tuning method",    "GridSearchCV"),
            ("Preprocessing",    "SimpleImputer + OneHotEncoder"),
            ("Train/Test split", "80% / 20%"),
            ("random_state",     "42"),
        ]
        for k, v in config_items:
            st.markdown(f"""
            <div style='display:flex; justify-content:space-between;
                        padding:5px 0; border-bottom:1px solid #f1f5f9;
                        font-size:0.86rem;'>
                <span style='color:#64748b;'>{k}</span>
                <span style='font-weight:600; color:#1e3a5f;'>{v}</span>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3 — ABOUT
# ─────────────────────────────────────────────────────────────────────────────
elif "ℹ️" in page:

    st.markdown("""
    <div style='background:linear-gradient(135deg,#1a2b4a,#2563eb);
                border-radius:16px; padding:28px 32px; margin-bottom:24px;'>
        <h1 style='color:#fff; margin:0; font-size:2rem;'>ℹ️ About This Project</h1>
        <p style='color:#93c5fd; margin:8px 0 0 0;'>
            A 30-day Machine Learning project — Loan Approval Prediction System.
        </p>
    </div>
    """, unsafe_allow_html=True)

    left3, right3 = st.columns([3, 2])

    with left3:
        # Project overview
        st.markdown('<div class="card card-blue">', unsafe_allow_html=True)
        st.markdown('<div class="sec-head">🎯 Project Overview</div>',
                    unsafe_allow_html=True)
        st.markdown("""
        This project builds a **Machine Learning-based Loan Approval System**
        that predicts whether a loan application will be approved or rejected
        based on applicant details.

        The system was built over **30 days**, progressively covering:

        - 📂 **Days 1–7** — Dataset exploration, Python fundamentals, EDA
        - 🤖 **Days 8–14** — Classification models, hyperparameter tuning
        - 📊 **Days 15–16** — Evaluation metrics, feature importance
        - 🔧 **Days 17–21** — ML pipeline, preprocessing integration
        - 🌐 **Days 22–25** — Streamlit web application
        - ✅ **Days 26–30** — Testing, documentation, deployment
        """)
        st.markdown('</div>', unsafe_allow_html=True)

        # ML pipeline
        st.markdown('<div class="card card-gold">', unsafe_allow_html=True)
        st.markdown('<div class="sec-head">🔄 ML Pipeline Flow</div>',
                    unsafe_allow_html=True)
        steps = [
            ("1", "Raw Input",          "11 applicant features entered in the form"),
            ("2", "SimpleImputer",      "Fills any missing values using median/mode"),
            ("3", "OneHotEncoder",      "Converts categories into 20 numeric features"),
            ("4", "Random Forest",      "300 decision trees vote on the outcome"),
            ("5", "Prediction Output",  "Approved (1) or Rejected (0) + probability"),
        ]
        for num, title, desc in steps:
            st.markdown(f"""
            <div style='display:flex; align-items:flex-start; margin-bottom:12px;'>
                <div style='background:#2563eb; color:#fff; border-radius:50%;
                            width:28px; height:28px; display:flex; align-items:center;
                            justify-content:center; font-weight:700; font-size:0.85rem;
                            flex-shrink:0; margin-right:14px; margin-top:2px;'>{num}</div>
                <div>
                    <div style='font-weight:700; color:#1e3a5f; font-size:0.92rem;'>{title}</div>
                    <div style='color:#64748b; font-size:0.82rem;'>{desc}</div>
                </div>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with right3:
        # Input features reference
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="sec-head">📋 Input Features</div>',
                    unsafe_allow_html=True)
        features = [
            ("Gender",             "Male / Female"),
            ("Married",            "Yes / No"),
            ("Dependents",         "0, 1, 2, 3+"),
            ("Education",          "Graduate / Not Graduate"),
            ("Self Employed",      "Yes / No"),
            ("Applicant Income",   "Monthly ₹"),
            ("Co-Appl. Income",    "Monthly ₹"),
            ("Loan Amount",        "₹ thousands"),
            ("Loan Term",          "Months"),
            ("Credit History",     "1.0 / 0.0"),
            ("Property Area",      "Urban/Semiurban/Rural"),
        ]
        for i, (feat, ftype) in enumerate(features, 1):
            st.markdown(f"""
            <div style='display:flex; justify-content:space-between;
                        padding:5px 0; border-bottom:1px solid #f1f5f9;
                        font-size:0.84rem;'>
                <span style='color:#374151;'><b>{i}.</b> {feat}</span>
                <span style='color:#2563eb; font-weight:600;'>{ftype}</span>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Dataset info
        st.markdown('<div class="card" style="margin-top:0;">', unsafe_allow_html=True)
        st.markdown('<div class="sec-head">🗂️ Dataset</div>', unsafe_allow_html=True)
        dataset_info = [
            ("Source",        "loan_train.csv"),
            ("Total rows",    "614 applicants"),
            ("Train split",   "491 rows (80%)"),
            ("Test split",    "123 rows (20%)"),
            ("Target",        "Loan_Status (Y/N)"),
            ("Approved",      "~68% of dataset"),
            ("Rejected",      "~32% of dataset"),
        ]
        for k, v in dataset_info:
            st.markdown(f"""
            <div style='display:flex; justify-content:space-between;
                        padding:5px 0; border-bottom:1px solid #f1f5f9;
                        font-size:0.84rem;'>
                <span style='color:#64748b;'>{k}</span>
                <span style='font-weight:600; color:#1e3a5f;'>{v}</span>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # How to run
        st.markdown('<div class="card card-green">', unsafe_allow_html=True)
        st.markdown('<div class="sec-head">▶️ How to Run</div>',
                    unsafe_allow_html=True)
        st.code("python -m streamlit run app.py", language="bash")
        st.caption("Opens at http://localhost:8501")
        st.markdown('</div>', unsafe_allow_html=True)


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; color:#94a3b8; font-size:0.78rem;
            padding:24px 0 8px 0; border-top:1px solid #e2e8f0; margin-top:24px;'>
    Loan Approval Prediction System &nbsp;·&nbsp;
    Random Forest Classifier &nbsp;·&nbsp;
    Accuracy: 81.30% &nbsp;·&nbsp;
    Built with Streamlit 🎈
</div>
""", unsafe_allow_html=True)
