# %% [markdown]
# # Day 21 - Complete Loan Approval ML Pipeline
#
# This workflow reuses the fitted preprocessing transformer and the already
# trained Random Forest. It does not fit preprocessing or retrain the model.
# Run the cells from top to bottom in VS Code.

# %% [markdown]
# ## 1. Imports and project paths
#
# Paths work whether the notebook kernel starts in the project root or in
# `notebooks/`. The output pipeline is saved in `models/`.

# %%
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

working_directory = Path.cwd()
root_candidates = [
    working_directory,
    working_directory.parent,
    working_directory / "Loan-Approval-Prediction",
]
if working_directory.name.casefold() == "notebooks":
    root_candidates.insert(0, working_directory.parent)

PROJECT_ROOT = None
for candidate in root_candidates:
    if (
        (candidate / "models" / "preprocessor.pkl").is_file()
        and (candidate / "dataset" / "loan_train.csv").is_file()
    ):
        PROJECT_ROOT = candidate.resolve()
        break

if PROJECT_ROOT is None:
    raise FileNotFoundError(
        "Could not locate the project root containing models/preprocessor.pkl "
        "and dataset/loan_train.csv."
    )

DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"
MODEL_PATH = MODELS_DIR / "best_loan_model.pkl"
RAW_DATA_PATH = DATASET_DIR / "loan_train.csv"
PROCESSED_TEST_PATH = DATASET_DIR / "test_processed.csv"
PIPELINE_PATH = MODELS_DIR / "loan_approval_pipeline.pkl"

for required_path in (
    PREPROCESSOR_PATH,
    MODEL_PATH,
    RAW_DATA_PATH,
    PROCESSED_TEST_PATH,
):
    if not required_path.is_file():
        raise FileNotFoundError(f"Required project file not found: {required_path}")

print("Project root:", PROJECT_ROOT)
print("Existing preprocessor:", PREPROCESSOR_PATH.name)
print("Existing model:", MODEL_PATH.name)

# %% [markdown]
# ## 2. Inspect the fitted preprocessor and model
#
# The preprocessor contains the fitted imputers and one-hot encoder. We check
# that its transformed feature names match the Random Forest's expected names
# before combining them.

# %%
preprocessor = joblib.load(PREPROCESSOR_PATH)
existing_model = joblib.load(MODEL_PATH)

if not hasattr(preprocessor, "feature_names_in_"):
    raise ValueError("The saved preprocessor does not expose fitted input feature names.")
if not hasattr(preprocessor, "get_feature_names_out"):
    raise ValueError("The saved preprocessor cannot report its output feature names.")
if not hasattr(existing_model, "feature_names_in_"):
    raise ValueError("The saved model does not expose its fitted feature names.")

raw_feature_names = list(preprocessor.feature_names_in_)
transformed_feature_names = list(preprocessor.get_feature_names_out())
model_feature_names = list(existing_model.feature_names_in_)

if transformed_feature_names != model_feature_names:
    raise ValueError(
        "Preprocessor output columns do not match the model's fitted columns."
    )

print("Preprocessor type:", type(preprocessor).__name__)
print("Raw input columns:", raw_feature_names)
print("Transformed feature count:", len(transformed_feature_names))
print("Model type:", type(existing_model).__name__)
print("Model classes:", existing_model.classes_.tolist())

# %% [markdown]
# ## 3. Combine the already-fitted steps and save the pipeline
#
# The fitted preprocessor returns a NumPy array. This small formatting step
# restores its known output column names so the Random Forest receives the
# same named features it saw during training. It does not fit either step.

# %%
to_dataframe = FunctionTransformer(
    func=pd.DataFrame,
    kw_args={"columns": transformed_feature_names},
    validate=False,
)

loan_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("feature_names", to_dataframe),
        ("classifier", existing_model),
    ]
)

joblib.dump(loan_pipeline, PIPELINE_PATH)
loaded_pipeline = joblib.load(PIPELINE_PATH)

print("Saved and reloaded pipeline:", PIPELINE_PATH)
print("Pipeline steps:", [name for name, _ in loaded_pipeline.steps])

# %% [markdown]
# ## 4. Try raw applicant details
#
# These rows contain the original applicant fields, not one-hot encoded
# columns. The pipeline applies the saved imputers and encoder before predicting.

# %%
sample_applicants = pd.DataFrame(
    [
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
            "Property_Area": "Urban",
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
            "Property_Area": "Rural",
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
            "Property_Area": "Semiurban",
        },
    ],
    columns=raw_feature_names,
)

sample_predictions = loaded_pipeline.predict(sample_applicants)
sample_probabilities = loaded_pipeline.predict_proba(sample_applicants)
approval_class_index = list(loaded_pipeline.classes_).index(1)

sample_results = sample_applicants.copy()
sample_results["Predicted_Loan_Status"] = np.where(
    sample_predictions == 1, "Approved", "Rejected"
)
sample_results["Approval_Probability"] = sample_probabilities[
    :, approval_class_index
]

sample_results.to_csv(REPORTS_DIR / "day21_sample_predictions.csv", index=False)
print(sample_results[["Predicted_Loan_Status", "Approval_Probability"]])

# %% [markdown]
# ## 5. Compare against the original model on the held-out test split
#
# We recreate the original deterministic split of the raw CSV. The saved
# preprocessor is only used with `transform`. We compare its output with the
# already processed test file, then compare predictions and probabilities
# between the pipeline and the original Random Forest.

# %%
raw_dataset = pd.read_csv(RAW_DATA_PATH)
if "Loan_Status" not in raw_dataset.columns:
    raise ValueError("The raw training dataset is missing the Loan_Status target.")

raw_features = raw_dataset.drop(columns=["Loan_ID", "Loan_Status"], errors="ignore")
raw_target = raw_dataset["Loan_Status"].map({"N": 0, "Y": 1})
if raw_target.isna().any():
    raise ValueError("Loan_Status contains values other than the expected Y/N labels.")

_, raw_test_features, _, raw_test_target = train_test_split(
    raw_features,
    raw_target.astype(int),
    test_size=0.2,
    random_state=42,
    stratify=raw_target.astype(int),
)

processed_test = pd.read_csv(PROCESSED_TEST_PATH)
if "Loan_Status" not in processed_test.columns:
    raise ValueError("The processed test dataset is missing the Loan_Status target.")

processed_test_features = processed_test.drop(columns="Loan_Status")
processed_test_target = processed_test["Loan_Status"].astype(int)

if list(processed_test_features.columns) != transformed_feature_names:
    raise ValueError("Processed test columns do not match the saved model's feature order.")
if not np.array_equal(raw_test_target.to_numpy(), processed_test_target.to_numpy()):
    raise ValueError("Raw and processed test labels do not align in row order.")

transformed_raw_test = loaded_pipeline[:-1].transform(raw_test_features)
raw_transform_matches_saved = np.allclose(
    transformed_raw_test.to_numpy(),
    processed_test_features.to_numpy(),
)
if not raw_transform_matches_saved:
    raise AssertionError(
        "Saved preprocessing output differs from dataset/test_processed.csv."
    )

original_predictions = existing_model.predict(processed_test_features)
pipeline_predictions = loaded_pipeline.predict(raw_test_features)
original_probabilities = existing_model.predict_proba(processed_test_features)
pipeline_probabilities = loaded_pipeline.predict_proba(raw_test_features)

predictions_match = np.array_equal(original_predictions, pipeline_predictions)
probabilities_match = np.allclose(
    original_probabilities,
    pipeline_probabilities,
    rtol=1e-12,
    atol=1e-12,
)
if not predictions_match or not probabilities_match:
    raise AssertionError(
        "Pipeline predictions/probabilities differ from the original model."
    )

evaluation = pd.DataFrame(
    [
        {
            "test_rows": len(processed_test_target),
            "accuracy": accuracy_score(processed_test_target, pipeline_predictions),
            "precision": precision_score(
                processed_test_target, pipeline_predictions, zero_division=0
            ),
            "recall": recall_score(
                processed_test_target, pipeline_predictions, zero_division=0
            ),
            "f1": f1_score(
                processed_test_target, pipeline_predictions, zero_division=0
            ),
            "roc_auc": roc_auc_score(
                processed_test_target,
                pipeline_probabilities[:, approval_class_index],
            ),
            "raw_transform_matches_saved_test": raw_transform_matches_saved,
            "predictions_match_existing_model": predictions_match,
            "probabilities_match_existing_model": probabilities_match,
        }
    ]
)

evaluation_path = REPORTS_DIR / "day21_pipeline_evaluation.csv"
evaluation.to_csv(evaluation_path, index=False)
print(evaluation.to_string(index=False))
print("Evaluation saved:", evaluation_path)

# %% [markdown]
# ## 6. Save pipeline information
#
# This JSON records the input/output feature schemas, estimator types and
# settings, and output artifact path for future reference.

# %%
transformer_summary = []
for name, transformer, columns in loaded_pipeline.named_steps[
    "preprocessor"
].transformers_:
    transformer_information = {
        "name": name,
        "transformer_type": type(transformer).__name__,
        "input_columns": [str(column) for column in columns],
    }
    if hasattr(transformer, "steps"):
        transformer_information["steps"] = []
        for step_name, step in transformer.steps:
            step_information = {
                "name": step_name,
                "estimator_type": type(step).__name__,
            }
            if hasattr(step, "categories_"):
                step_information["fitted_categories"] = [
                    [str(category) for category in categories]
                    for categories in step.categories_
                ]
            transformer_information["steps"].append(step_information)
    transformer_summary.append(transformer_information)

pipeline_information = {
    "pipeline_artifact": str(PIPELINE_PATH.relative_to(PROJECT_ROOT)),
    "preprocessor_artifact": str(PREPROCESSOR_PATH.relative_to(PROJECT_ROOT)),
    "classifier_artifact": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
    "steps": [
        {
            "name": name,
            "estimator_type": type(estimator).__name__,
        }
        for name, estimator in loaded_pipeline.steps
    ],
    "raw_input_features": raw_feature_names,
    "transformed_features": transformed_feature_names,
    "class_labels": [int(label) for label in loaded_pipeline.classes_],
    "preprocessing_transformers": transformer_summary,
    "scaler": "Not present in the saved preprocessor.",
    "classifier_parameters": existing_model.get_params(),
    "retrained_classifier": False,
    "refitted_preprocessor": False,
}

information_path = REPORTS_DIR / "day21_pipeline_info.json"
with information_path.open("w", encoding="utf-8") as file:
    json.dump(pipeline_information, file, indent=2, default=str)

print("Pipeline information saved:", information_path)
print("Day 21 pipeline checks completed successfully.")
