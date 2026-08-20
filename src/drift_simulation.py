from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "Telco_customer_churn.xlsx"
)

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "gradient_boosting_pipeline.joblib"
)


# ============================================================
# 2. LOAD DATA AND MODEL
# ============================================================

print("=" * 60)
print("DRIFT SIMULATION")
print("=" * 60)

print("\nLoading dataset...")

df = pd.read_excel(DATA_PATH)

print(f"Dataset loaded: {df.shape}")

print("\nLoading saved model...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully.")


# ============================================================
# 3. FEATURE COLUMNS
# ============================================================

FEATURE_COLUMNS = [
    "Gender",
    "Senior Citizen",
    "Partner",
    "Dependents",
    "Tenure Months",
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
    "Monthly Charges",
    "Total Charges",
    "CLTV",
]


# ============================================================
# 4. PREPARE FEATURES
# ============================================================

baseline = df[FEATURE_COLUMNS].copy()

# Convert Total Charges to numeric.
baseline["Total Charges"] = pd.to_numeric(
    baseline["Total Charges"],
    errors="coerce"
)

# Keep only rows where the model features are valid.
valid_mask = baseline.notna().all(axis=1)

baseline = baseline.loc[valid_mask].reset_index(drop=True)

# Keep corresponding labels.
y_baseline = (
    df.loc[valid_mask, "Churn Label"]
    .reset_index(drop=True)
)

# Convert labels:
# No -> 0
# Yes -> 1

y_baseline = (
    y_baseline
    .map({"No": 0, "Yes": 1})
    .astype(int)
)

print(
    f"\nBaseline dataset after cleaning: "
    f"{baseline.shape}"
)


# ============================================================
# 5. CREATE DRIFTED DATASET
# ============================================================

drifted = baseline.copy()

rng = np.random.default_rng(42)


# ------------------------------------------------------------
# Numerical drift
# ------------------------------------------------------------

# Increase Monthly Charges by 20%.

drifted["Monthly Charges"] = (
    drifted["Monthly Charges"] * 1.20
)


# Increase Tenure Months for approximately 30% of customers.

drift_mask = rng.random(len(drifted)) < 0.30

drifted.loc[
    drift_mask,
    "Tenure Months"
] = (
    drifted.loc[
        drift_mask,
        "Tenure Months"
    ] + 12
)


# ------------------------------------------------------------
# Categorical drift
# ------------------------------------------------------------

# Shift approximately 25% of customers toward
# Month-to-month contracts.

categorical_mask = rng.random(len(drifted)) < 0.25

drifted.loc[
    categorical_mask,
    "Contract"
] = "Month-to-month"


# ============================================================
# 6. NUMERICAL DISTRIBUTION COMPARISON
# ============================================================

numerical_columns = [
    "Tenure Months",
    "Monthly Charges",
    "Total Charges",
    "CLTV",
]

print("\n")
print("=" * 60)
print("NUMERICAL FEATURE COMPARISON")
print("=" * 60)

numerical_results = []

for column in numerical_columns:

    baseline_mean = baseline[column].mean()
    drifted_mean = drifted[column].mean()

    baseline_std = baseline[column].std()
    drifted_std = drifted[column].std()

    mean_change_percent = (
        (drifted_mean - baseline_mean)
        / baseline_mean
    ) * 100

    numerical_results.append({
        "feature": column,
        "baseline_mean": round(
            baseline_mean,
            2
        ),
        "drifted_mean": round(
            drifted_mean,
            2
        ),
        "baseline_std": round(
            baseline_std,
            2
        ),
        "drifted_std": round(
            drifted_std,
            2
        ),
        "mean_change_percent": round(
            mean_change_percent,
            2
        ),
    })


numerical_results_df = pd.DataFrame(
    numerical_results
)

print(
    numerical_results_df.to_string(
        index=False
    )
)


# ============================================================
# 7. CATEGORICAL DISTRIBUTION COMPARISON
# ============================================================

categorical_columns = [
    "Contract",
    "Internet Service",
    "Payment Method",
]

print("\n")
print("=" * 60)
print("CATEGORICAL FEATURE COMPARISON")
print("=" * 60)


for column in categorical_columns:

    print(f"\n--- {column} ---")

    baseline_distribution = (
        baseline[column]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    drifted_distribution = (
        drifted[column]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    comparison = pd.DataFrame({
        "baseline_percent":
            baseline_distribution,

        "drifted_percent":
            drifted_distribution,
    }).fillna(0)

    print(
        comparison.to_string()
    )


# ============================================================
# 8. MODEL PREDICTIONS
# ============================================================

print("\n")
print("=" * 60)
print("MODEL PREDICTION DISTRIBUTION")
print("=" * 60)

print("\nGenerating baseline predictions...")

baseline_predictions = model.predict(
    baseline
)

print("Generating drifted predictions...")

drifted_predictions = model.predict(
    drifted
)


# ============================================================
# 9. PREDICTION PROBABILITIES
# ============================================================

baseline_probabilities = (
    model.predict_proba(baseline)[:, 1]
)

drifted_probabilities = (
    model.predict_proba(drifted)[:, 1]
)


# ============================================================
# 10. PREDICTION DISTRIBUTION
# ============================================================

baseline_labels = np.where(
    baseline_predictions == 1,
    "Yes",
    "No"
)

drifted_labels = np.where(
    drifted_predictions == 1,
    "Yes",
    "No"
)


baseline_prediction_distribution = (
    pd.Series(baseline_labels)
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

drifted_prediction_distribution = (
    pd.Series(drifted_labels)
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)


prediction_comparison = pd.DataFrame({
    "baseline_percent":
        baseline_prediction_distribution,

    "drifted_percent":
        drifted_prediction_distribution,
}).fillna(0)


print("\nPrediction distribution:")

print(
    prediction_comparison.to_string()
)


# ============================================================
# 11. PREDICTED CHURN CHANGE
# ============================================================

baseline_churn_rate = (
    baseline_prediction_distribution
    .get("Yes", 0)
)

drifted_churn_rate = (
    drifted_prediction_distribution
    .get("Yes", 0)
)

prediction_change = (
    drifted_churn_rate
    - baseline_churn_rate
)


print("\n")
print("=" * 60)
print("PREDICTION DRIFT SUMMARY")
print("=" * 60)

print(
    f"\nBaseline predicted churn: "
    f"{baseline_churn_rate:.2f}%"
)

print(
    f"Drifted predicted churn: "
    f"{drifted_churn_rate:.2f}%"
)

print(
    f"Change in predicted churn: "
    f"{prediction_change:+.2f} percentage points"
)


# ============================================================
# 12. PERFORMANCE COMPARISON
# ============================================================

print("\n")
print("=" * 60)
print("MODEL PERFORMANCE COMPARISON")
print("=" * 60)


# Baseline metrics

baseline_accuracy = accuracy_score(
    y_baseline,
    baseline_predictions
)

baseline_precision = precision_score(
    y_baseline,
    baseline_predictions,
    zero_division=0
)

baseline_recall = recall_score(
    y_baseline,
    baseline_predictions,
    zero_division=0
)

baseline_f1 = f1_score(
    y_baseline,
    baseline_predictions,
    zero_division=0
)

baseline_roc_auc = roc_auc_score(
    y_baseline,
    baseline_probabilities
)


# Drifted metrics

drifted_accuracy = accuracy_score(
    y_baseline,
    drifted_predictions
)

drifted_precision = precision_score(
    y_baseline,
    drifted_predictions,
    zero_division=0
)

drifted_recall = recall_score(
    y_baseline,
    drifted_predictions,
    zero_division=0
)

drifted_f1 = f1_score(
    y_baseline,
    drifted_predictions,
    zero_division=0
)

drifted_roc_auc = roc_auc_score(
    y_baseline,
    drifted_probabilities
)


# ============================================================
# 13. PERFORMANCE TABLE
# ============================================================

performance_comparison = pd.DataFrame({

    "metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "ROC-AUC",
    ],

    "baseline": [
        baseline_accuracy,
        baseline_precision,
        baseline_recall,
        baseline_f1,
        baseline_roc_auc,
    ],

    "drifted": [
        drifted_accuracy,
        drifted_precision,
        drifted_recall,
        drifted_f1,
        drifted_roc_auc,
    ],
})


performance_comparison["change"] = (
    performance_comparison["drifted"]
    - performance_comparison["baseline"]
)


performance_comparison["baseline"] = (
    performance_comparison["baseline"]
    .round(4)
)

performance_comparison["drifted"] = (
    performance_comparison["drifted"]
    .round(4)
)

performance_comparison["change"] = (
    performance_comparison["change"]
    .round(4)
)


print("\n")

print(
    performance_comparison.to_string(
        index=False
    )
)


# ============================================================
# 14. PERFORMANCE CHANGE SUMMARY
# ============================================================

f1_change = (
    drifted_f1
    - baseline_f1
)

accuracy_change = (
    drifted_accuracy
    - baseline_accuracy
)

roc_auc_change = (
    drifted_roc_auc
    - baseline_roc_auc
)


print("\n")
print("=" * 60)
print("PERFORMANCE CHANGE")
print("=" * 60)

print(
    f"\nAccuracy change: "
    f"{accuracy_change:+.4f}"
)

print(
    f"F1-score change: "
    f"{f1_change:+.4f}"
)

print(
    f"ROC-AUC change: "
    f"{roc_auc_change:+.4f}"
)


# ============================================================
# 15. INTERPRETATION
# ============================================================

print("\n")
print("=" * 60)
print("INTERPRETATION")
print("=" * 60)

print(
    """
A synthetic distribution shift was introduced into
the customer data.

Numerical drift:
- Monthly Charges were increased by approximately 20%.
- A subset of Tenure Months was increased by 12 months.

Categorical drift:
- A portion of customers was shifted toward
  Month-to-month contracts.

The same saved preprocessing + model pipeline was
then applied to both the baseline and drifted datasets.

The experiment compares:

1. Input feature distributions.
2. Model prediction distributions.
3. Model performance using the available
   Churn Label ground-truth values.

Important:
The drifted feature values are synthetic modifications.
The original Churn Label values are retained as the
ground truth for this simulation.

Therefore, any performance change should be interpreted
as a simulated impact of distribution shift, not as
evidence of real production degradation.
"""
)


# ============================================================
# 16. FINAL CLASSIFICATION
# ============================================================

print("\n")
print("=" * 60)
print("DRIFT CLASSIFICATION")
print("=" * 60)

if abs(prediction_change) < 1.0:

    print(
        "\nPrediction distribution changed only slightly."
    )

else:

    print(
        "\nPrediction distribution changed noticeably."
    )


if f1_change < -0.02:

    print(
        "F1-score decreased noticeably."
    )

    print(
        "This indicates simulated performance degradation."
    )

else:

    print(
        "No substantial F1-score degradation was observed."
    )


print(
    "\nThe experiment demonstrates how data drift "
    "and model-performance changes can be monitored."
)

print(
    "\nDrift simulation completed successfully."
)

print("=" * 60)