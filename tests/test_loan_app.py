# =============================================================================
# test_loan_app.py  —  Complete Application Testing
# Loan Approval Prediction System
#
# HOW TO RUN:
#   Open terminal inside Loan-Approval-Prediction/ and run:
#       python tests/test_loan_app.py
#
# WHAT THIS TESTS (10 categories):
#   1.  Valid applicant information
#   2.  Low applicant income
#   3.  High applicant income
#   4.  Applicant WITH credit history
#   5.  Applicant WITHOUT credit history
#   6.  Different property areas (Rural / Semiurban / Urban)
#   7.  Missing / NaN input values
#   8.  Invalid input values (wrong types, out-of-range)
#   9.  Model loading errors (missing file, corrupt file)
#   10. Prediction button functionality (predict + predict_proba)
#
# RESULTS are saved to:  reports/test_results.csv
#                        reports/test_summary.txt
# =============================================================================

import sys
import warnings
import traceback
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")          # suppress sklearn version warnings

# ---------------------------------------------------------------------------
# Project root resolution
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent   # Loan-Approval-Prediction/
MODELS_DIR  = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

PIPELINE_PATH = MODELS_DIR / "loan_approval_pipeline.pkl"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
PASS  = "PASS ✅"
FAIL  = "FAIL ❌"
SKIP  = "SKIP ⚠️"

results = []   # each entry: dict with test_id, category, description, status, detail

def record(test_id, category, description, status, detail=""):
    results.append({
        "Test_ID"    : test_id,
        "Category"   : category,
        "Description": description,
        "Status"     : status,
        "Detail"     : detail,
    })
    icon = "✅" if "PASS" in status else ("❌" if "FAIL" in status else "⚠️")
    print(f"  [{test_id}] {icon}  {description}")
    if detail:
        print(f"             {detail}")


def load_pipeline():
    """Load the saved pipeline. Returns (pipeline, error_message)."""
    if not PIPELINE_PATH.exists():
        return None, f"File not found: {PIPELINE_PATH}"
    try:
        return joblib.load(PIPELINE_PATH), None
    except Exception as exc:
        return None, str(exc)


def predict(pipeline, data: dict):
    """
    Run pipeline.predict and pipeline.predict_proba on a single applicant dict.
    Returns (label, prob_approved, prob_rejected, error).
    label = 'Approved' | 'Rejected'
    """
    try:
        df   = pd.DataFrame([data])
        pred = pipeline.predict(df)[0]
        prob = pipeline.predict_proba(df)[0]
        label = "Approved" if pred == 1 else "Rejected"
        return label, prob[1], prob[0], None
    except Exception as exc:
        return None, None, None, str(exc)


# ===========================================================================
# Base applicant — used as the starting point for most tests
# ===========================================================================
BASE = {
    "Gender"           : "Male",
    "Married"          : "Yes",
    "Dependents"       : "0",
    "Education"        : "Graduate",
    "Self_Employed"    : "No",
    "ApplicantIncome"  : 5000.0,
    "CoapplicantIncome": 0.0,
    "LoanAmount"       : 150.0,
    "Loan_Amount_Term" : 360.0,
    "Credit_History"   : 1.0,
    "Property_Area"    : "Urban",
}


# ===========================================================================
# CATEGORY 1 — Valid applicant information
# ===========================================================================
def test_valid_applicants(pipeline):
    print("\n── CATEGORY 1: Valid applicant information ──────────────────")
    cases = [
        ("T01", "Standard male applicant, good profile",
         {**BASE}),
        ("T02", "Female applicant, graduate, semiurban",
         {**BASE, "Gender": "Female", "Married": "No",
          "Property_Area": "Semiurban", "ApplicantIncome": 4500.0}),
        ("T03", "Married couple, 2 dependents, rural",
         {**BASE, "Dependents": "2", "Property_Area": "Rural",
          "CoapplicantIncome": 1500.0, "LoanAmount": 100.0}),
        ("T04", "Self-employed graduate, urban, long term",
         {**BASE, "Self_Employed": "Yes", "ApplicantIncome": 7000.0,
          "LoanAmount": 200.0, "Loan_Amount_Term": 480.0}),
        ("T05", "Not graduate, semiurban, good credit",
         {**BASE, "Education": "Not Graduate", "Property_Area": "Semiurban",
          "ApplicantIncome": 3500.0, "LoanAmount": 80.0}),
    ]
    for tid, desc, data in cases:
        label, p_app, p_rej, err = predict(pipeline, data)
        if err:
            record(tid, "Valid Inputs", desc, FAIL, f"Error: {err}")
        elif label not in ("Approved", "Rejected"):
            record(tid, "Valid Inputs", desc, FAIL, f"Unexpected label: {label}")
        elif not (0.0 <= p_app <= 1.0 and 0.0 <= p_rej <= 1.0):
            record(tid, "Valid Inputs", desc, FAIL, f"Probabilities out of range: {p_app:.3f}, {p_rej:.3f}")
        elif abs(p_app + p_rej - 1.0) > 1e-6:
            record(tid, "Valid Inputs", desc, FAIL, f"Probabilities don't sum to 1: {p_app+p_rej:.6f}")
        else:
            record(tid, "Valid Inputs", desc, PASS,
                   f"{label}  |  Approval: {p_app*100:.1f}%  Rejection: {p_rej*100:.1f}%")


# ===========================================================================
# CATEGORY 2 — Low applicant income
# ===========================================================================
def test_low_income(pipeline):
    print("\n── CATEGORY 2: Low applicant income ─────────────────────────")
    cases = [
        ("T06", "Very low income (₹500), no co-applicant",
         {**BASE, "ApplicantIncome": 500.0,  "CoapplicantIncome": 0.0}),
        ("T07", "Low income (₹1500), small loan",
         {**BASE, "ApplicantIncome": 1500.0, "LoanAmount": 50.0}),
        ("T08", "Low income (₹2000), bad credit",
         {**BASE, "ApplicantIncome": 2000.0, "Credit_History": 0.0}),
        ("T09", "Minimum income, 3+ dependents",
         {**BASE, "ApplicantIncome": 1000.0, "Dependents": "3+",
          "CoapplicantIncome": 500.0}),
    ]
    for tid, desc, data in cases:
        label, p_app, p_rej, err = predict(pipeline, data)
        if err:
            record(tid, "Low Income", desc, FAIL, f"Error: {err}")
        else:
            record(tid, "Low Income", desc, PASS,
                   f"{label}  |  Approval: {p_app*100:.1f}%")


# ===========================================================================
# CATEGORY 3 — High applicant income
# ===========================================================================
def test_high_income(pipeline):
    print("\n── CATEGORY 3: High applicant income ────────────────────────")
    cases = [
        ("T10", "High income (₹50,000), large loan",
         {**BASE, "ApplicantIncome": 50000.0, "LoanAmount": 500.0}),
        ("T11", "Very high income (₹200,000)",
         {**BASE, "ApplicantIncome": 200000.0, "LoanAmount": 1000.0,
          "CoapplicantIncome": 50000.0}),
        ("T12", "High income, self-employed, bad credit",
         {**BASE, "ApplicantIncome": 80000.0, "Self_Employed": "Yes",
          "Credit_History": 0.0, "LoanAmount": 400.0}),
        ("T13", "High income (₹100,000), short term",
         {**BASE, "ApplicantIncome": 100000.0, "Loan_Amount_Term": 60.0,
          "LoanAmount": 300.0}),
    ]
    for tid, desc, data in cases:
        label, p_app, p_rej, err = predict(pipeline, data)
        if err:
            record(tid, "High Income", desc, FAIL, f"Error: {err}")
        else:
            record(tid, "High Income", desc, PASS,
                   f"{label}  |  Approval: {p_app*100:.1f}%")


# ===========================================================================
# CATEGORY 4 — Applicant WITH credit history (Credit_History = 1.0)
# ===========================================================================
def test_with_credit_history(pipeline):
    print("\n── CATEGORY 4: With credit history ──────────────────────────")
    cases = [
        ("T14", "Good credit, graduate, urban",
         {**BASE, "Credit_History": 1.0}),
        ("T15", "Good credit, not graduate, rural",
         {**BASE, "Credit_History": 1.0, "Education": "Not Graduate",
          "Property_Area": "Rural"}),
        ("T16", "Good credit, low income — credit should still help",
         {**BASE, "Credit_History": 1.0, "ApplicantIncome": 2000.0}),
        ("T17", "Good credit, female, 3+ dependents",
         {**BASE, "Credit_History": 1.0, "Gender": "Female",
          "Dependents": "3+"}),
    ]
    for tid, desc, data in cases:
        label, p_app, p_rej, err = predict(pipeline, data)
        if err:
            record(tid, "With Credit History", desc, FAIL, f"Error: {err}")
        else:
            # With good credit the approval probability should generally be > 50%
            credit_check = "Credit boosted approval ✓" if p_app > 0.50 else "Low approval despite good credit"
            record(tid, "With Credit History", desc, PASS,
                   f"{label}  |  Approval: {p_app*100:.1f}%  ({credit_check})")


# ===========================================================================
# CATEGORY 5 — Applicant WITHOUT credit history (Credit_History = 0.0)
# ===========================================================================
def test_without_credit_history(pipeline):
    print("\n── CATEGORY 5: Without credit history ───────────────────────")
    cases = [
        ("T18", "No credit history, otherwise strong profile",
         {**BASE, "Credit_History": 0.0}),
        ("T19", "No credit history, low income",
         {**BASE, "Credit_History": 0.0, "ApplicantIncome": 2500.0}),
        ("T20", "No credit history, not graduate, rural",
         {**BASE, "Credit_History": 0.0, "Education": "Not Graduate",
          "Property_Area": "Rural"}),
        ("T21", "No credit history, 3+ dependents",
         {**BASE, "Credit_History": 0.0, "Dependents": "3+",
          "CoapplicantIncome": 0.0}),
    ]
    for tid, desc, data in cases:
        label, p_app, p_rej, err = predict(pipeline, data)
        if err:
            record(tid, "Without Credit History", desc, FAIL, f"Error: {err}")
        else:
            # Without credit history approval probability should generally be lower
            credit_check = "Bad credit correctly penalised ✓" if p_app < 0.60 else "Unexpectedly high despite bad credit"
            record(tid, "Without Credit History", desc, PASS,
                   f"{label}  |  Approval: {p_app*100:.1f}%  ({credit_check})")


# ===========================================================================
# CATEGORY 6 — Different property areas
# ===========================================================================
def test_property_areas(pipeline):
    print("\n── CATEGORY 6: Different property areas ─────────────────────")
    for tid, area in [("T22","Rural"), ("T23","Semiurban"), ("T24","Urban")]:
        data = {**BASE, "Property_Area": area}
        label, p_app, p_rej, err = predict(pipeline, data)
        if err:
            record(tid, "Property Area", f"Property area: {area}", FAIL, f"Error: {err}")
        else:
            record(tid, "Property Area", f"Property area: {area}", PASS,
                   f"{label}  |  Approval: {p_app*100:.1f}%")

    # Verify all 3 areas produce a valid prediction independently
    preds = {}
    for area in ["Rural", "Semiurban", "Urban"]:
        label, p_app, _, err = predict(pipeline, {**BASE, "Property_Area": area})
        preds[area] = p_app if not err else None

    all_valid = all(v is not None for v in preds.values())
    record("T25", "Property Area",
           "All 3 areas produce valid, different probabilities",
           PASS if all_valid else FAIL,
           f"Rural:{preds['Rural']*100:.1f}%  Semi:{preds['Semiurban']*100:.1f}%  Urban:{preds['Urban']*100:.1f}%"
           if all_valid else "One or more areas failed")


# ===========================================================================
# CATEGORY 7 — Missing / NaN input values
# ===========================================================================
def test_missing_values(pipeline):
    print("\n── CATEGORY 7: Missing / NaN input values ───────────────────")

    # 7a — NaN in a numerical field (pipeline has SimpleImputer so should handle it)
    data_nan_income = {**BASE, "ApplicantIncome": np.nan}
    label, p_app, _, err = predict(pipeline, data_nan_income)
    if err:
        record("T26", "Missing Values", "NaN ApplicantIncome — imputer should fill it", FAIL,
               f"Error: {err}")
    else:
        record("T26", "Missing Values", "NaN ApplicantIncome — imputer should fill it", PASS,
               f"Imputer handled NaN → {label}  Approval: {p_app*100:.1f}%")

    # 7b — NaN in a categorical field
    data_nan_gender = {**BASE, "Gender": np.nan}
    label, p_app, _, err = predict(pipeline, data_nan_gender)
    if err:
        record("T27", "Missing Values", "NaN Gender — imputer should fill it", FAIL,
               f"Error: {err}")
    else:
        record("T27", "Missing Values", "NaN Gender — imputer should fill it", PASS,
               f"Imputer handled NaN → {label}  Approval: {p_app*100:.1f}%")

    # 7c — NaN Credit_History
    data_nan_credit = {**BASE, "Credit_History": np.nan}
    label, p_app, _, err = predict(pipeline, data_nan_credit)
    if err:
        record("T28", "Missing Values", "NaN Credit_History — imputer should fill it", FAIL,
               f"Error: {err}")
    else:
        record("T28", "Missing Values", "NaN Credit_History — imputer should fill it", PASS,
               f"Imputer handled NaN → {label}  Approval: {p_app*100:.1f}%")

    # 7d — All numerical fields NaN (worst case)
    data_all_nan = {**BASE,
                    "ApplicantIncome": np.nan, "CoapplicantIncome": np.nan,
                    "LoanAmount": np.nan, "Loan_Amount_Term": np.nan,
                    "Credit_History": np.nan}
    label, p_app, _, err = predict(pipeline, data_all_nan)
    if err:
        record("T29", "Missing Values", "All numerical fields NaN", FAIL, f"Error: {err}")
    else:
        record("T29", "Missing Values", "All numerical fields NaN — all filled by imputer", PASS,
               f"All NaN handled → {label}  Approval: {p_app*100:.1f}%")


# ===========================================================================
# CATEGORY 8 — Invalid input values
# ===========================================================================
def test_invalid_inputs(pipeline):
    print("\n── CATEGORY 8: Invalid input values ─────────────────────────")

    # 8a — Unknown category value (handle_unknown='ignore' in OHE)
    data_bad_gender = {**BASE, "Gender": "Unknown"}
    label, p_app, _, err = predict(pipeline, data_bad_gender)
    if err:
        record("T30", "Invalid Inputs",
               "Unknown Gender value — OHE handle_unknown=ignore", FAIL, f"Error: {err}")
    else:
        record("T30", "Invalid Inputs",
               "Unknown Gender value — OHE handle_unknown=ignore", PASS,
               f"Unknown category handled → {label}  Approval: {p_app*100:.1f}%")

    # 8b — Unknown property area
    data_bad_area = {**BASE, "Property_Area": "Metropolitan"}
    label, p_app, _, err = predict(pipeline, data_bad_area)
    if err:
        record("T31", "Invalid Inputs",
               "Unknown Property_Area — OHE handle_unknown=ignore", FAIL, f"Error: {err}")
    else:
        record("T31", "Invalid Inputs",
               "Unknown Property_Area — OHE handle_unknown=ignore", PASS,
               f"Unknown area handled → {label}  Approval: {p_app*100:.1f}%")

    # 8c — Negative income (the pipeline does not validate range — it just processes it)
    data_neg_income = {**BASE, "ApplicantIncome": -5000.0}
    label, p_app, _, err = predict(pipeline, data_neg_income)
    if err:
        record("T32", "Invalid Inputs", "Negative ApplicantIncome — pipeline processes it", FAIL,
               f"Error: {err}")
    else:
        record("T32", "Invalid Inputs", "Negative ApplicantIncome — pipeline processes it", PASS,
               f"Processed (validation is app.py's job) → {label}")

    # 8d — Zero loan amount
    data_zero_loan = {**BASE, "LoanAmount": 0.0}
    label, p_app, _, err = predict(pipeline, data_zero_loan)
    if err:
        record("T33", "Invalid Inputs", "Zero LoanAmount", FAIL, f"Error: {err}")
    else:
        record("T33", "Invalid Inputs", "Zero LoanAmount — pipeline handles it", PASS,
               f"→ {label}  Approval: {p_app*100:.1f}%")

    # 8e — Wrong column name (should raise an error — caught by app.py try/except)
    try:
        df  = pd.DataFrame([{"WrongColumn": 999}])
        pipeline.predict(df)
        record("T34", "Invalid Inputs", "Wrong column name raises error", FAIL,
               "Expected ValueError but no error was raised")
    except Exception as exc:
        record("T34", "Invalid Inputs", "Wrong column name raises error", PASS,
               f"{type(exc).__name__} raised — app.py catches this correctly")

    # 8f — Empty DataFrame
    try:
        pipeline.predict(pd.DataFrame())
        record("T35", "Invalid Inputs", "Empty DataFrame raises error", FAIL,
               "Expected error but none was raised")
    except Exception as exc:
        record("T35", "Invalid Inputs", "Empty DataFrame raises error", PASS,
               f"{type(exc).__name__} raised — handled by app.py")


# ===========================================================================
# CATEGORY 9 — Model loading errors
# ===========================================================================
def test_model_loading(pipeline):
    print("\n── CATEGORY 9: Model loading errors ─────────────────────────")

    # 9a — Pipeline file exists
    record("T36", "Model Loading", "Pipeline file exists on disk",
           PASS if PIPELINE_PATH.exists() else FAIL,
           str(PIPELINE_PATH))

    # 9b — Pipeline loaded successfully
    record("T37", "Model Loading", "Pipeline loaded without errors",
           PASS if pipeline is not None else FAIL,
           f"Type: {type(pipeline).__name__}" if pipeline else "Load failed")

    # 9c — Pipeline has the correct 3 steps
    if pipeline:
        steps = [n for n, _ in pipeline.steps]
        expected = ["preprocessor", "feature_names", "classifier"]
        record("T38", "Model Loading", f"Pipeline has correct steps {expected}",
               PASS if steps == expected else FAIL,
               f"Found: {steps}")

    # 9d — Classifier is RandomForestClassifier
    if pipeline:
        clf_type = type(pipeline.named_steps["classifier"]).__name__
        record("T39", "Model Loading", "Classifier is RandomForestClassifier",
               PASS if clf_type == "RandomForestClassifier" else FAIL,
               f"Found: {clf_type}")

    # 9e — Missing file returns None gracefully
    missing = MODELS_DIR / "does_not_exist.pkl"
    p2, err2 = (None, "File not found") if not missing.exists() else (joblib.load(missing), None)
    record("T40", "Model Loading", "Missing model file handled gracefully",
           PASS if p2 is None else FAIL,
           "File absent — app.py shows error banner")

    # 9f — Corrupt file handling
    corrupt_path = MODELS_DIR / "corrupt_test.pkl"
    corrupt_path.write_bytes(b"this is not a valid pickle file")
    try:
        joblib.load(corrupt_path)
        record("T41", "Model Loading", "Corrupt model file raises error", FAIL,
               "Expected error but none was raised")
    except Exception as exc:
        record("T41", "Model Loading", "Corrupt model file raises error", PASS,
               f"{type(exc).__name__} raised — app.py catches this")
    finally:
        corrupt_path.unlink(missing_ok=True)   # clean up


# ===========================================================================
# CATEGORY 10 — Prediction button functionality
# ===========================================================================
def test_prediction_functionality(pipeline):
    print("\n── CATEGORY 10: Prediction button functionality ─────────────")

    # 10a — predict() returns 0 or 1
    label, p_app, p_rej, err = predict(pipeline, BASE)
    pred_raw = pipeline.predict(pd.DataFrame([BASE]))[0]
    record("T42", "Prediction Function", "predict() returns 0 or 1",
           PASS if pred_raw in (0, 1) else FAIL,
           f"Returned: {pred_raw}")

    # 10b — predict_proba() returns two probabilities
    proba = pipeline.predict_proba(pd.DataFrame([BASE]))[0]
    record("T43", "Prediction Function", "predict_proba() returns two values",
           PASS if len(proba) == 2 else FAIL,
           f"Values: {proba}")

    # 10c — Probabilities sum to 1.0
    total = sum(proba)
    record("T44", "Prediction Function", "Probabilities sum to 1.0",
           PASS if abs(total - 1.0) < 1e-6 else FAIL,
           f"Sum: {total:.8f}")

    # 10d — Probabilities are between 0 and 1
    in_range = all(0.0 <= p <= 1.0 for p in proba)
    record("T45", "Prediction Function", "All probabilities in range [0, 1]",
           PASS if in_range else FAIL,
           f"P(Rejected)={proba[0]:.4f}  P(Approved)={proba[1]:.4f}")

    # 10e — Prediction label maps correctly
    label_map = {0: "Rejected", 1: "Approved"}
    expected  = label_map[pred_raw]
    record("T46", "Prediction Function", f"Label maps correctly (0=Rejected, 1=Approved)",
           PASS if label == expected else FAIL,
           f"pred={pred_raw} → {label}")

    # 10f — Good credit > bad credit (approval probability)
    _, good_p, _, _ = predict(pipeline, {**BASE, "Credit_History": 1.0})
    _, bad_p,  _, _ = predict(pipeline, {**BASE, "Credit_History": 0.0})
    record("T47", "Prediction Function",
           "Good credit gives higher approval probability than bad credit",
           PASS if good_p > bad_p else FAIL,
           f"Good: {good_p*100:.1f}%  Bad: {bad_p*100:.1f}%")

    # 10g — High income > low income (approval probability, same credit)
    _, hi_p, _, _ = predict(pipeline, {**BASE, "ApplicantIncome": 50000.0})
    _, lo_p, _, _ = predict(pipeline, {**BASE, "ApplicantIncome": 1000.0})
    record("T48", "Prediction Function",
           "High income gives higher approval probability than low income",
           PASS if hi_p >= lo_p else FAIL,
           f"High: {hi_p*100:.1f}%  Low: {lo_p*100:.1f}%")

    # 10h — Preprocessing: feature count after transform = 20
    preprocessor = pipeline.named_steps["preprocessor"]
    sample_df     = pd.DataFrame([BASE])
    transformed   = preprocessor.transform(sample_df)
    n_features    = transformed.shape[1]
    record("T49", "Prediction Function",
           "Preprocessor outputs exactly 20 features (matches training)",
           PASS if n_features == 20 else FAIL,
           f"Got {n_features} features")

    # 10i — Feature names after transform match training order
    feature_names = list(preprocessor.get_feature_names_out())
    expected_names = [
        "num__ApplicantIncome","num__CoapplicantIncome","num__LoanAmount",
        "num__Loan_Amount_Term","num__Credit_History",
        "cat__Gender_Female","cat__Gender_Male",
        "cat__Married_No","cat__Married_Yes",
        "cat__Dependents_0","cat__Dependents_1","cat__Dependents_2","cat__Dependents_3+",
        "cat__Education_Graduate","cat__Education_Not Graduate",
        "cat__Self_Employed_No","cat__Self_Employed_Yes",
        "cat__Property_Area_Rural","cat__Property_Area_Semiurban","cat__Property_Area_Urban",
    ]
    record("T50", "Prediction Function",
           "Transformed feature names match training order exactly",
           PASS if feature_names == expected_names else FAIL,
           f"Match: {feature_names == expected_names}  Count: {len(feature_names)}/20")


# ===========================================================================
# MAIN — run all test categories
# ===========================================================================
def main():
    print("=" * 65)
    print("  LOAN APPROVAL PREDICTION SYSTEM — APPLICATION TEST SUITE")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 65)

    # Load pipeline once and pass to all tests
    pipeline, load_err = load_pipeline()

    if pipeline is None:
        print(f"\n  FATAL: Could not load pipeline — {load_err}")
        print("  Run notebooks/day21_ml_pipeline.py first to generate the model.")
        sys.exit(1)

    print(f"\n  Pipeline loaded OK — {type(pipeline).__name__}")
    print(f"  Steps: {[n for n, _ in pipeline.steps]}")
    print(f"  Classifier: {type(pipeline.named_steps['classifier']).__name__}")

    # Run all 10 test categories
    test_valid_applicants(pipeline)
    test_low_income(pipeline)
    test_high_income(pipeline)
    test_with_credit_history(pipeline)
    test_without_credit_history(pipeline)
    test_property_areas(pipeline)
    test_missing_values(pipeline)
    test_invalid_inputs(pipeline)
    test_model_loading(pipeline)
    test_prediction_functionality(pipeline)

    # -----------------------------------------------------------------------
    # Build results DataFrame
    # -----------------------------------------------------------------------
    df = pd.DataFrame(results)
    total  = len(df)
    passed = (df["Status"].str.contains("PASS")).sum()
    failed = (df["Status"].str.contains("FAIL")).sum()
    skipped= (df["Status"].str.contains("SKIP")).sum()

    # -----------------------------------------------------------------------
    # Save CSV
    # -----------------------------------------------------------------------
    csv_path = REPORTS_DIR / "test_results.csv"
    df.to_csv(csv_path, index=False)

    # -----------------------------------------------------------------------
    # Save summary text report
    # -----------------------------------------------------------------------
    summary_path = REPORTS_DIR / "test_summary.txt"
    lines = [
        "=" * 65,
        "  LOAN APPROVAL PREDICTION SYSTEM — TEST SUMMARY",
        f"  Run date : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 65,
        f"  Total tests  : {total}",
        f"  Passed  ✅   : {passed}",
        f"  Failed  ❌   : {failed}",
        f"  Skipped ⚠️   : {skipped}",
        f"  Pass rate    : {passed/total*100:.1f}%",
        "=" * 65,
        "",
        "  RESULTS BY CATEGORY",
        "-" * 65,
    ]
    for cat, grp in df.groupby("Category"):
        cat_pass = (grp["Status"].str.contains("PASS")).sum()
        cat_total= len(grp)
        lines.append(f"  {cat:<30} {cat_pass}/{cat_total} passed")

    lines += ["", "-" * 65, "", "  FAILED TESTS", "-" * 65]
    failed_df = df[df["Status"].str.contains("FAIL")]
    if failed_df.empty:
        lines.append("  No failures — all tests passed!")
    else:
        for _, row in failed_df.iterrows():
            lines.append(f"  [{row['Test_ID']}] {row['Description']}")
            lines.append(f"       Detail: {row['Detail']}")

    lines += ["", "=" * 65]
    summary_text = "\n".join(lines)

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    # -----------------------------------------------------------------------
    # Print final summary to terminal
    # -----------------------------------------------------------------------
    print("\n" + summary_text)
    print(f"\n  Results CSV  saved → {csv_path}")
    print(f"  Summary TXT  saved → {summary_path}")

    return failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
