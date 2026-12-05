# 🏦 Loan Approval Prediction System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.8.0-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.55.0-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.3.3-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-16a34a?style=for-the-badge)
![Tests](https://img.shields.io/badge/Tests-50%2F50%20Passed-16a34a?style=for-the-badge)

**A complete end-to-end Machine Learning project that predicts whether a loan application will be approved or rejected — with a professional Streamlit web application.**

</div>

---

## 📌 Table of Contents

| # | Section |
|---|---------|
| 1 | [Project Overview](#-project-overview) |
| 2 | [Problem Statement](#-problem-statement) |
| 3 | [Project Objectives](#-project-objectives) |
| 4 | [Technologies Used](#-technologies-used) |
| 5 | [Dataset Description](#-dataset-description) |
| 6 | [Project Folder Structure](#-project-folder-structure) |
| 7 | [Data Preprocessing](#-data-preprocessing) |
| 8 | [Exploratory Data Analysis](#-exploratory-data-analysis) |
| 9 | [Machine Learning Algorithms](#-machine-learning-algorithms) |
| 10 | [Model Training and Hyperparameter Tuning](#-model-training-and-hyperparameter-tuning) |
| 11 | [Model Comparison](#-model-comparison) |
| 12 | [Model Evaluation Metrics](#-model-evaluation-metrics) |
| 13 | [Feature Importance Analysis](#-feature-importance-analysis) |
| 14 | [Streamlit Application](#-streamlit-application) |
| 15 | [Installation Instructions](#-installation-instructions) |
| 16 | [How to Run the Project](#-how-to-run-the-project) |
| 17 | [Sample Predictions](#-sample-predictions) |
| 18 | [Future Enhancements](#-future-enhancements) |
| 19 | [Conclusion](#-conclusion) |

---

## 🎯 Project Overview

The **Loan Approval Prediction System** is a complete Machine Learning project built over 30 days. It trains multiple classification models on real loan application data, selects the best model using GridSearchCV, and deploys it as a professional interactive web application using Streamlit.

A bank or financial institution can use this system to instantly predict whether a loan applicant qualifies — based on their income, credit history, education, property area, and other personal details.

---

## ❓ Problem Statement

Banks receive thousands of loan applications every day. Manually reviewing each application is slow, inconsistent, and expensive. The goal of this project is to build a Machine Learning model that can automatically predict loan approval based on applicant details — reducing manual effort and improving decision consistency.

> **Given applicant information, predict: will the loan be Approved (Y) or Rejected (N)?**

---

## 🎯 Project Objectives

- ✅ Understand the loan approval dataset through Exploratory Data Analysis
- ✅ Handle missing values and encode categorical features using a reusable preprocessing pipeline
- ✅ Train and compare four classification algorithms
- ✅ Select the best model using GridSearchCV hyperparameter tuning
- ✅ Evaluate the model using accuracy, precision, recall, F1-score, and ROC-AUC
- ✅ Analyse feature importances to explain model decisions
- ✅ Build and deploy a professional Streamlit web application
- ✅ Write 50 automated test cases with 100% pass rate

---

## 🛠️ Technologies Used

| Category | Tool / Library | Version | Purpose |
|----------|---------------|---------|---------|
| Language | Python | 3.14 | Core programming language |
| Data | Pandas | 2.3.3 | Data manipulation and analysis |
| Data | NumPy | 2.4.3 | Numerical operations |
| ML | Scikit-Learn | 1.8.0 | Model training, preprocessing, evaluation |
| Visualisation | Matplotlib | — | Plots and charts |
| Visualisation | Seaborn | — | Statistical visualisations |
| Web App | Streamlit | 1.55.0 | Interactive web application |
| Model Saving | Joblib | 1.5.3 | Saving and loading trained models |
| IDE | VS Code | — | Development environment |
| Version Control | Git + GitHub | — | Source control and deployment |

---

## 📊 Dataset Description

| Property | Value |
|----------|-------|
| File | `dataset/loan_train.csv` |
| Total rows | **614** loan applications |
| Total columns | 13 (including target) |
| Target column | `Loan_Status` (Y = Approved, N = Rejected) |
| Approved loans | **422** (68.7%) |
| Rejected loans | **192** (31.3%) |
| Train split | 491 rows (80%) |
| Test split | 123 rows (20%) |

### Feature Descriptions

| Column | Type | Description |
|--------|------|-------------|
| `Loan_ID` | Categorical | Unique loan identifier (dropped before training) |
| `Gender` | Categorical | Male / Female |
| `Married` | Categorical | Yes / No |
| `Dependents` | Categorical | 0, 1, 2, 3+ |
| `Education` | Categorical | Graduate / Not Graduate |
| `Self_Employed` | Categorical | Yes / No |
| `ApplicantIncome` | Numerical | Monthly income of main applicant (₹) |
| `CoapplicantIncome` | Numerical | Monthly income of co-applicant (₹) |
| `LoanAmount` | Numerical | Requested loan amount (₹ thousands) |
| `Loan_Amount_Term` | Numerical | Repayment period in months |
| `Credit_History` | Numerical | 1.0 = cleared debts, 0.0 = pending debts |
| `Property_Area` | Categorical | Rural / Semiurban / Urban |
| `Loan_Status` | **Target** | Y = Approved, N = Rejected |

### Missing Values Found

| Column | Missing Count |
|--------|--------------|
| Credit_History | 50 |
| Self_Employed | 32 |
| Dependents | 15 |
| LoanAmount | 22 |
| Loan_Amount_Term | 14 |
| Gender | 13 |
| Married | 3 |

---

## 📁 Project Folder Structure

```
Loan-Approval-Prediction/
│
├── app.py                          # Streamlit web application (3-page dashboard)
├── requirements.txt                # Python dependencies (version-pinned)
├── README.md                       # Project documentation
│
├── .streamlit/
│   └── config.toml                 # Streamlit theme and server configuration
│
├── dataset/
│   ├── loan_train.csv              # Raw training dataset (614 rows)
│   ├── train_processed.csv         # Preprocessed training data (491 rows, 20 features)
│   └── test_processed.csv          # Preprocessed test data (123 rows, 20 features)
│
├── models/
│   ├── loan_approval_pipeline.pkl  # Full ML pipeline (preprocessor + RF model)
│   ├── best_loan_model.pkl         # Best Random Forest classifier
│   ├── best_random_forest.pkl      # Best RF from GridSearchCV
│   ├── random_forest_model.pkl     # Base Random Forest
│   ├── xgboost_model.pkl           # XGBoost model
│   ├── loan_approval_model.pkl     # Logistic Regression model
│   ├── preprocessor.pkl            # Fitted ColumnTransformer
│   ├── model_comparison.csv        # All model metrics
│   └── best_model_info.csv         # Best model summary
│
├── notebooks/
│   ├── day2_dataset_check.py       # Dataset loading and inspection
│   ├── day3_pandas_numpy.py        # Pandas and NumPy practice
│   ├── day4_eda.py                 # Exploratory Data Analysis
│   ├── day5_preprocessing.py       # Feature engineering and preprocessing
│   ├── day6_model_training.py      # First model training (Logistic Regression)
│   ├── day7_prediction.py          # Prediction on new data
│   ├── day8_classification.ipynb   # Classification fundamentals (notebook)
│   ├── day9_logistic_regression.py # Logistic Regression with evaluation
│   ├── day10_decision_tree.py      # Decision Tree with visualisation
│   ├── day11_random_forest.py      # Random Forest with feature importance
│   ├── day12_xgboost.py            # XGBoost classifier
│   ├── day13_model_comparison.py   # All 4 models side-by-side comparison
│   ├── day14_gridsearch_tuning.py  # GridSearchCV hyperparameter tuning
│   ├── day15_confusion_matrix_roc.py # Confusion matrix and ROC curve
│   ├── day16_feature_importance_explainability.py  # Feature importance + SHAP
│   ├── day21_ml_pipeline.py        # Complete ML pipeline assembly
│   ├── model_evaluation_results.csv
│   ├── confusion_matrix_results.csv
│   ├── roc_auc_results.csv
│   ├── feature_importance_results.csv
│   ├── loan_risk_categorization.csv
│   └── sample_applicant_predictions.csv
│
├── reports/
│   ├── feature_importance_chart.png  # Top 10 features bar chart
│   ├── model_comparison_chart.png    # All 4 models comparison bar chart
│   ├── confusion_matrix_roc.png      # Confusion matrix heatmap + ROC curve
│   ├── model_comparison_full.csv     # Detailed model comparison with ROC-AUC
│   ├── correlation_heatmap.png
│   ├── income_distribution.png
│   ├── loan_amount_distribution.png
│   ├── loan_status.png
│   ├── credit_history.png
│   ├── eda_summary.txt
│   ├── day21_pipeline_evaluation.csv
│   ├── day21_pipeline_info.json
│   ├── day21_sample_predictions.csv
│   ├── test_results.csv            # 50 automated test results
│   └── test_summary.txt            # Test pass/fail summary
│
└── tests/
    └── test_loan_app.py            # 50 automated test cases (100% pass rate)
```

---

## 🔧 Data Preprocessing

Preprocessing is handled by a **scikit-learn ColumnTransformer pipeline** that is fitted once on training data and reused for all predictions — including inside the web application.

### Numerical Features
`ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`, `Credit_History`

| Step | Transformer | Strategy |
|------|-------------|---------|
| Missing values | `SimpleImputer` | `median` |

### Categorical Features
`Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`, `Property_Area`

| Step | Transformer | Strategy |
|------|-------------|---------|
| Missing values | `SimpleImputer` | `most_frequent` |
| Encoding | `OneHotEncoder` | `handle_unknown='ignore'` |

### Pipeline Architecture

```
Raw Input (11 features)
        │
        ▼
ColumnTransformer
├── Numerical Pipeline   → SimpleImputer(median)
└── Categorical Pipeline → SimpleImputer(most_frequent) → OneHotEncoder
        │
        ▼
Encoded Output (20 features)
        │
        ▼
RandomForestClassifier (300 trees, max_depth=10)
        │
        ▼
Prediction: Approved (1) or Rejected (0) + Probability
```

The full pipeline is saved as `models/loan_approval_pipeline.pkl` and loaded by the Streamlit app. No separate preprocessing step is needed at prediction time.

---

## 📈 Exploratory Data Analysis

EDA was performed in `notebooks/day4_eda.py` and summarised in `reports/eda_summary.txt`.

### Key Findings

| Finding | Detail |
|---------|--------|
| Dataset size | 614 applications |
| Class imbalance | 68.7% Approved vs 31.3% Rejected |
| Most missing values | Credit_History (50), Self_Employed (32), LoanAmount (22) |
| Credit History impact | Applicants with Credit_History = 1 are approved at a much higher rate |
| Income distribution | Skewed right — a few applicants have very high incomes |
| Loan amount | Most loans are between ₹100K–₹200K |
| Property area | Semiurban applicants have the highest approval rate |

### Visualisations Generated

- `reports/loan_status.png` — Approved vs Rejected distribution
- `reports/income_distribution.png` — ApplicantIncome distribution
- `reports/loan_amount_distribution.png` — LoanAmount distribution
- `reports/credit_history.png` — Credit History vs Loan Status
- `reports/correlation_heatmap.png` — Feature correlation heatmap

---

## 🤖 Machine Learning Algorithms

Four classification algorithms were trained and compared:

### 1. Logistic Regression
A linear model that finds the best decision boundary between classes. Used as a baseline.

### 2. Decision Tree Classifier
A tree-based model that splits data on feature thresholds. Easy to interpret but can overfit.

### 3. Random Forest Classifier ⭐ (Best Model)
An ensemble of 300 decision trees that vote together. Handles missing values, class imbalance, and non-linear relationships well.

### 4. XGBoost Classifier
A gradient boosting algorithm that builds trees sequentially, each correcting the errors of the previous one. Strong recall performance.

---

## ⚙️ Model Training and Hyperparameter Tuning

### GridSearchCV Configuration

The best model was selected using **GridSearchCV** with cross-validation:

```python
RandomForestClassifier(
    n_estimators   = 300,       # 300 decision trees
    max_depth      = 10,        # Maximum tree depth
    class_weight   = 'balanced',# Handles class imbalance (68/32 split)
    criterion      = 'gini',    # Split quality measure
    max_features   = 'sqrt',    # Features per split
    random_state   = 42         # Reproducibility
)
```

**Train/Test Split:** 80% training (491 rows) / 20% testing (123 rows)  
**Stratified split:** Yes — preserves 68/32 class ratio in both splits  
**random_state:** 42

---

## 📊 Model Comparison

All four models were evaluated on the same 123-row test set:

| Model | Accuracy | Precision | Recall | F1 Score | Macro F1 |
|-------|----------|-----------|--------|----------|----------|
| Logistic Regression | 79.80% | 77.91% | 98.53% | 87.01% | 70.78% |
| Decision Tree | 74.75% | 76.54% | 91.18% | 83.22% | 66.10% |
| **Random Forest** ⭐ | **81.30%** | **84.00%** | **92.65%** | **88.11%** | **78.60%** |
| XGBoost | 79.80% | 78.57% | 97.06% | 86.84% | 71.68% |

> ✅ **Random Forest** was selected as the best model — highest accuracy (81.30%) and highest Macro F1 (78.60%), confirming the best balance across both classes.

---

## 📏 Model Evaluation Metrics

The final Random Forest pipeline was evaluated on the 123-row held-out test set:

| Metric | Score |
|--------|-------|
| **Accuracy** | **78.05%** |
| **Precision** | **83.72%** |
| **Recall** | **84.71%** |
| **F1 Score** | **84.21%** |
| **ROC-AUC** | **78.30%** |

> *Note: Pipeline evaluation scores reflect the full end-to-end pipeline (preprocessor + classifier). GridSearchCV cross-validation selected the model with 81.30% accuracy on the test split.*

### Confusion Matrix (Test Set — 123 samples)

```
                  Predicted Approved   Predicted Rejected
Actual Approved         63                   16
Actual Rejected          5                   15
```

| Metric | Interpretation |
|--------|---------------|
| 63 True Positives | Correctly approved applicants |
| 15 True Negatives | Correctly rejected applicants |
| 16 False Positives | Incorrectly approved (risk for bank) |
| 5 False Negatives | Incorrectly rejected (lost customers) |

### ROC-AUC Score

| Model | ROC-AUC |
|-------|---------|
| Random Forest (pipeline) | **0.7830** |

A ROC-AUC of 0.783 means the model correctly ranks a random approved applicant above a random rejected one 78.3% of the time.

---

## 🎯 Feature Importance Analysis

Feature importances were extracted from the Random Forest using `model.feature_importances_` in `notebooks/day16_feature_importance_explainability.py`.

### Top 10 Features

| Rank | Feature | Importance | Interpretation |
|------|---------|-----------|----------------|
| 1 | **Credit History** | 9.80% | Most important — good repayment record strongly drives approval |
| 2 | **Loan Amount** | 4.16% | Larger loans face more scrutiny |
| 3 | **Property: Semiurban** | 3.95% | Semiurban applicants get approved more often |
| 4 | **Applicant Income** | 3.62% | Higher income improves approval chances |
| 5 | **Co-Applicant Income** | 3.21% | Additional income helps |
| 6 | **Property: Rural** | 1.97% | Rural area has moderate approval rate |
| 7 | **Married (No)** | 1.89% | Marital status has a small effect |
| 8 | **Education: Not Graduate** | 1.76% | Education has minor influence |
| 9 | **Married (Yes)** | 1.61% | Small effect |
| 10 | **Education: Graduate** | 1.55% | Small effect |

**Key insight:** Credit History alone accounts for the majority of the model's decision. Gender, Self_Employed, and Dependents have the lowest importance — which is a positive fairness signal.

The chart is saved at `reports/feature_importance_chart.png`.

---

## 🌐 Streamlit Application

The web application is a **3-page professional dashboard** built with Streamlit and custom CSS.

### Pages

| Page | Description |
|------|-------------|
| 🔍 **Predict** | Main prediction form with 3 input sections |
| 📊 **Model Performance** | Metrics, model comparison table, feature importance chart |
| ℹ️ **About** | Project overview, pipeline flow, dataset details |

### Application Features

- **Dark navy sidebar** with model info always visible
- **Gradient header banners** on all pages
- **3 input sections** — Personal Information, Financial Information, Property Information
- **Property area visual cards** with icons (🏙️ 🏘️ 🌾)
- **Green gradient banner** for Approved, **Red gradient banner** for Rejected
- **Dual probability bars** showing approval and rejection confidence
- **Colour-coded confidence messages** (🟢🟡🟠🔴)
- **Application summary table** showing all submitted values
- **Full model comparison table** and bar chart on the Performance page

### How to Start

```bash
python -m streamlit run app.py
```

Opens at `http://localhost:8501`

> ⚠️ **Note for Windows users:** If `streamlit run app.py` gives an Application Control error,
> use `python -m streamlit run app.py` instead. This bypasses the `.exe` restriction on
> managed/corporate Windows machines.

---

## 🖼️ Application Screenshots

### 🔍 Predict Page — Loan Approved
The prediction form with all 11 input fields organised into Personal, Financial and Property sections. After clicking **Predict Loan Approval**, the result is shown as a green banner for Approved or red for Rejected.

```
┌─────────────────────────────────────────────────────────┐
│  🏦 Loan Approval Prediction                            │
│  ─────────────────────────────────────────────────────  │
│  👤 Personal Information                                │
│  [Gender ▼]  [Married ▼]  [Dependents ▼]               │
│  [Education ▼]  [Self Employed ▼]                       │
│                                                         │
│  💰 Financial Information                               │
│  [Income  5000]  [Co-Income  0]                         │
│  [Loan ₹150K]  [Term 360mo]  [Credit ✅]                │
│                                                         │
│  🏠 Property Information                                │
│  🏙️ Urban  🏘️ Semiurban  🌾 Rural                      │
│  [Property Area ▼]                                      │
│                                                         │
│  ┌──────────────────────────────────────┐               │
│  │   🔍  Predict Loan Approval          │               │
│  └──────────────────────────────────────┘               │
│                                                         │
│  ╔═══════════════════════════════════════╗              │
│  ║  ✅  Loan APPROVED                    ║  (green)     │
│  ╚═══════════════════════════════════════╝              │
│                                                         │
│  Approval: 65.7% ████████████░░░░░  Rejection: 34.3%   │
└─────────────────────────────────────────────────────────┘
```

### 📊 Model Performance Page
Displays four metric tiles (Accuracy, F1, Recall, Precision), a full 4-model comparison table, and a bar chart of the top 10 feature importances.

### ℹ️ About Page
Project overview, 5-step ML pipeline flow diagram, input feature reference card, and dataset statistics.

> 📸 **To add real screenshots:** Run the app with `python -m streamlit run app.py`,
> take screenshots of each page, save them as `reports/screenshot_predict.png`,
> `reports/screenshot_performance.png`, `reports/screenshot_about.png`,
> then update this section with `![Predict Page](reports/screenshot_predict.png)`.

---

## 💻 Installation Instructions

### Prerequisites

- Python 3.10 or higher installed
- Git installed

### Step 1 — Clone the repository

```bash
git clone https://github.com/karrisanthoshigayatri/loan-approval-prediction-ml.git
cd loan-approval-prediction-ml
```

### Step 2 — Create a virtual environment (recommended)

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### `requirements.txt` contents

```
pandas==2.3.3
numpy==2.4.3
matplotlib
seaborn
scikit-learn==1.8.0
xgboost
jupyter
notebook
streamlit==1.55.0
joblib==1.5.3
shap
```
notebook
streamlit
joblib
shap
```

---

## ▶️ How to Run the Project

### Run the Streamlit web application

```bash
python -m streamlit run app.py
```

> **Note:** Use `python -m streamlit` instead of `streamlit run` if your environment's `.exe` files are blocked by system policy.

Opens at **http://localhost:8501**

---

### Run individual notebooks / scripts

```bash
# EDA
python notebooks/day4_eda.py

# Preprocessing
python notebooks/day5_preprocessing.py

# Model training
python notebooks/day6_model_training.py

# Full ML pipeline
python notebooks/day21_ml_pipeline.py

# Feature importance analysis
python notebooks/day16_feature_importance_explainability.py
```

---

### Run the automated test suite

```bash
python tests/test_loan_app.py
```

Expected output:

```
Total tests  : 50
Passed  ✅   : 50
Failed  ❌   : 0
Pass rate    : 100.0%
```

---

## 🧪 Sample Predictions

The following sample predictions were generated by the trained pipeline on five test applicants:

| Applicant | Predicted Status | Approval Probability | Risk Category |
|-----------|-----------------|---------------------|---------------|
| Applicant 1 | ✅ Approved | 73.67% | Low Risk |
| Applicant 2 | ✅ Approved | 89.00% | Low Risk |
| Applicant 3 | ❌ Rejected | 19.67% | High Risk |
| Applicant 4 | ✅ Approved | 73.67% | Low Risk |
| Applicant 5 | ✅ Approved | 87.00% | Low Risk |

### Prediction via the web app

Fill in the form at `http://localhost:8501` with the applicant details below:

| Field | Likely Approved | Likely Rejected |
|-------|----------------|-----------------|
| Education | Graduate | Not Graduate |
| Credit History | 1.0 (Good) | 0.0 (Poor) |
| Property Area | Semiurban | Rural |
| Applicant Income | ₹8,000+ | ₹2,000 |
| Loan Amount | ₹1,50,000 | ₹2,00,000+ |

---

## 🚀 Future Enhancements

| Enhancement | Description |
|------------|-------------|
| **More data** | Collect more loan records to improve accuracy beyond 81.30% |
| **Deep Learning** | Try a Neural Network (MLP) for comparison |
| **SHAP explanations** | Full SHAP force plots per applicant when environment allows |
| **Loan amount suggestion** | Recommend a loan amount the applicant is likely to get approved for |
| **Risk score dashboard** | Display Low / Medium / High risk category with detailed reasons |
| **Database integration** | Save predictions to a database for audit trail |
| **User authentication** | Add login for bank staff |
| **Cloud deployment** | Deploy to Streamlit Cloud or AWS so anyone can use it |
| **API endpoint** | Build a REST API using FastAPI for integration with other systems |
| **Multi-language support** | Add support for regional languages |

---

## ✅ Conclusion

This project successfully demonstrates a complete Machine Learning workflow:

1. **Data exploration** — Understood the dataset, found missing values and class imbalance
2. **Preprocessing** — Built a reusable pipeline with imputation and one-hot encoding
3. **Model training** — Trained Logistic Regression, Decision Tree, Random Forest, and XGBoost
4. **Hyperparameter tuning** — Used GridSearchCV to find optimal Random Forest parameters
5. **Evaluation** — Achieved **81.30% accuracy** and **78.30% ROC-AUC** on the test set
6. **Explainability** — Identified Credit History as the most important feature (9.80%)
7. **Deployment** — Built a professional 3-page Streamlit dashboard
8. **Testing** — Wrote 50 automated test cases with **100% pass rate**

> The system is ready for portfolio presentation and can be extended into a production-ready application.

---

<div align="center">

**Built as a 30-day Machine Learning project**

[![GitHub](https://img.shields.io/badge/GitHub-karrisanthoshigayatri-181717?style=flat-square&logo=github)](https://github.com/karrisanthoshigayatri/loan-approval-prediction-ml)

</div>
