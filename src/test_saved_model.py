from pathlib import Path
import joblib
import pandas as pd


# ============================================================
# 1. PROJECT PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "gradient_boosting_pipeline.joblib"


# ============================================================
# 2. LOAD SAVED PIPELINE
# ============================================================

print("=" * 60)
print("LOADING SAVED MODEL")
print("=" * 60)

pipeline = joblib.load(MODEL_PATH)

print("Model loaded successfully!")
print(f"Model path: {MODEL_PATH}")


# ============================================================
# 3. CREATE SAMPLE CUSTOMER
# ============================================================

sample_customer = pd.DataFrame([
    {
        "Gender": "Male",
        "Senior Citizen": "No",
        "Partner": "Yes",
        "Dependents": "No",
        "Tenure Months": 12,
        "Phone Service": "Yes",
        "Multiple Lines": "No",
        "Internet Service": "Fiber optic",
        "Online Security": "No",
        "Online Backup": "No",
        "Device Protection": "No",
        "Tech Support": "No",
        "Streaming TV": "Yes",
        "Streaming Movies": "Yes",
        "Contract": "Month-to-month",
        "Paperless Billing": "Yes",
        "Payment Method": "Electronic check",
        "Monthly Charges": 85.50,
        "Total Charges": 1026.00,
        "CLTV": 4500
    }
])


# ============================================================
# 4. MAKE PREDICTION
# ============================================================

prediction = pipeline.predict(sample_customer)

probability = pipeline.predict_proba(sample_customer)[:, 1]


# ============================================================
# 5. DISPLAY RESULT
# ============================================================

prediction_label = "Yes" if prediction[0] == 1 else "No"

print("\n" + "=" * 60)
print("PREDICTION RESULT")
print("=" * 60)

print(f"Predicted Churn: {prediction_label}")
print(f"Churn Probability: {probability[0]:.4f}")
print(f"Churn Probability: {probability[0] * 100:.2f}%")


# ============================================================
# 6. FINAL MESSAGE
# ============================================================

print("\nSaved Pipeline prediction completed successfully!")