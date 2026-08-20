from pathlib import Path
import json
import time

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
)
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "Telco_customer_churn.xlsx"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "gradient_boosting_pipeline.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"


# ============================================================
# 2. CONFIGURATION
# ============================================================

RANDOM_STATE = 42
TARGET = "Churn Label"


# ============================================================
# 3. LOAD DATA
# ============================================================

print("=" * 60)
print("LOADING DATASET")
print("=" * 60)

df = pd.read_excel(DATA_PATH)

print(f"Dataset shape: {df.shape}")


# ============================================================
# 4. REMOVE UNNECESSARY / LEAKAGE COLUMNS
# ============================================================

columns_to_drop = [
    "CustomerID",
    "Churn Reason",
    "Churn Value",
    "Churn Score",
    "Country",
    "State",
    "City",
    "Zip Code",
    "Lat Long",
    "Latitude",
    "Longitude",
    "Count",
]

df = df.drop(columns=columns_to_drop)


# ============================================================
# 5. CONVERT TOTAL CHARGES TO NUMERIC
# ============================================================

df["Total Charges"] = pd.to_numeric(
    df["Total Charges"].astype(str).str.strip(),
    errors="coerce",
)


# ============================================================
# 6. SEPARATE FEATURES AND TARGET
# ============================================================

X = df.drop(columns=[TARGET])

y = df[TARGET].map({
    "No": 0,
    "Yes": 1
}).astype(int)


print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

print("\nTarget distribution:")
print(y.value_counts())


# ============================================================
# 7. TRAIN / VALIDATION / TEST SPLIT
# ============================================================

# 60% training
# 20% validation
# 20% final test

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=RANDOM_STATE,
    stratify=y,
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp,
)


print("\nData split:")
print(f"Training:   {len(X_train)}")
print(f"Validation: {len(X_val)}")
print(f"Test:       {len(X_test)}")


# ============================================================
# 8. DEFINE FEATURE TYPES
# ============================================================

categorical_columns = [
    "Gender",
    "Senior Citizen",
    "Partner",
    "Dependents",
    "Phone Service",
    "Multiple Lines",
    "Internet Service",
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Contract",
    "Paperless Billing",
    "Payment Method",
]

numerical_columns = [
    "Tenure Months",
    "Monthly Charges",
    "Total Charges",
    "CLTV",
]


# ============================================================
# 9. NUMERICAL PREPROCESSING
# ============================================================

numerical_pipeline = SklearnPipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
        (
            "scaler",
            StandardScaler(),
        ),
    ]
)


# ============================================================
# 10. CATEGORICAL PREPROCESSING
# ============================================================

categorical_pipeline = SklearnPipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            ),
        ),
    ]
)


# ============================================================
# 11. COMBINE PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numerical_pipeline,
            numerical_columns,
        ),
        (
            "cat",
            categorical_pipeline,
            categorical_columns,
        ),
    ]
)


# ============================================================
# 12. BUILD PRODUCTION PIPELINE
# ============================================================

pipeline = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor,
        ),
        (
            "smote",
            SMOTE(
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "model",
            GradientBoostingClassifier(
                random_state=RANDOM_STATE,
            ),
        ),
    ]
)


# ============================================================
# 13. HYPERPARAMETER GRID
# ============================================================

param_grid = {
    "model__n_estimators": [
        100,
        150,
        200,
    ],
    "model__learning_rate": [
        0.03,
        0.05,
        0.1,
    ],
    "model__max_depth": [
        2,
        3,
    ],
}


# ============================================================
# 14. HYPERPARAMETER TUNING
# ============================================================

print("\n" + "=" * 60)
print("HYPERPARAMETER TUNING")
print("=" * 60)

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=3,
    n_jobs=-1,
    verbose=1,
)


start_time = time.perf_counter()

grid_search.fit(
    X_train,
    y_train,
)

tuning_time = time.perf_counter() - start_time


print("\nBest parameters:")
print(grid_search.best_params_)

print(f"\nBest cross-validation F1-score:")
print(f"{grid_search.best_score_:.4f}")

print(f"\nTuning time: {tuning_time:.2f} seconds")


# ============================================================
# 15. VALIDATION EVALUATION
# ============================================================

best_pipeline = grid_search.best_estimator_

y_val_pred = best_pipeline.predict(X_val)
y_val_prob = best_pipeline.predict_proba(X_val)[:, 1]


validation_metrics = {
    "accuracy": accuracy_score(y_val, y_val_pred),
    "precision": precision_score(
        y_val,
        y_val_pred,
        zero_division=0,
    ),
    "recall": recall_score(
        y_val,
        y_val_pred,
        zero_division=0,
    ),
    "f1_score": f1_score(
        y_val,
        y_val_pred,
        zero_division=0,
    ),
    "roc_auc": roc_auc_score(
        y_val,
        y_val_prob,
    ),
}


print("\n" + "=" * 60)
print("VALIDATION RESULTS")
print("=" * 60)

for metric, value in validation_metrics.items():
    print(f"{metric}: {value:.4f}")


# ============================================================
# 16. REFIT ON TRAIN + VALIDATION
# ============================================================

print("\n" + "=" * 60)
print("FINAL TRAINING")
print("=" * 60)

X_train_full = pd.concat(
    [X_train, X_val],
    axis=0,
)

y_train_full = pd.concat(
    [y_train, y_val],
    axis=0,
)


# Create a fresh copy of the best pipeline
final_pipeline = grid_search.best_estimator_


start_time = time.perf_counter()

final_pipeline.fit(
    X_train_full,
    y_train_full,
)

final_training_time = time.perf_counter() - start_time


# ============================================================
# 17. FINAL TEST EVALUATION
# ============================================================

start_time = time.perf_counter()

y_test_pred = final_pipeline.predict(X_test)
y_test_prob = final_pipeline.predict_proba(X_test)[:, 1]

prediction_time = time.perf_counter() - start_time


test_metrics = {
    "accuracy": accuracy_score(
        y_test,
        y_test_pred,
    ),
    "precision": precision_score(
        y_test,
        y_test_pred,
        zero_division=0,
    ),
    "recall": recall_score(
        y_test,
        y_test_pred,
        zero_division=0,
    ),
    "f1_score": f1_score(
        y_test,
        y_test_pred,
        zero_division=0,
    ),
    "roc_auc": roc_auc_score(
        y_test,
        y_test_prob,
    ),
    "training_time_seconds": final_training_time,
    "prediction_time_seconds": prediction_time,
}


print("\n" + "=" * 60)
print("FINAL TEST RESULTS")
print("=" * 60)

for metric, value in test_metrics.items():
    print(f"{metric}: {value:.4f}")


print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_test_pred,
        target_names=["No Churn", "Churn"],
        zero_division=0,
    )
)


# ============================================================
# 18. SAVE COMPLETE PIPELINE
# ============================================================

joblib.dump(
    final_pipeline,
    MODEL_PATH,
)


# ============================================================
# 19. SAVE METADATA / METRICS
# ============================================================

results = {
    "model": "GradientBoostingClassifier",
    "selection_metric": "F1-score",
    "random_state": RANDOM_STATE,
    "best_parameters": grid_search.best_params_,
    "best_cv_f1": grid_search.best_score_,
    "validation_metrics": validation_metrics,
    "test_metrics": test_metrics,
}


with open(
    METRICS_PATH,
    "w",
) as f:
    json.dump(
        results,
        f,
        indent=4,
    )


# ============================================================
# 20. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 60)
print("MODEL SAVED SUCCESSFULLY")
print("=" * 60)

print(f"Pipeline: {MODEL_PATH}")
print(f"Metrics:  {METRICS_PATH}")

print("\nTraining completed successfully!")