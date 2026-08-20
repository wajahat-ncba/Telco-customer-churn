from pathlib import Path
import time

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# ============================================================
# 1. PROJECT PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "gradient_boosting_pipeline.joblib"
)


# ============================================================
# 2. MODEL VERSION
# ============================================================

MODEL_VERSION = "1.0.0"


# ============================================================
# 3. MONITORING VARIABLES
# ============================================================

prediction_count = 0
total_latency_ms = 0.0


# ============================================================
# 4. LOAD SAVED MODEL
# ============================================================

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    raise RuntimeError(
        f"Could not load model from {MODEL_PATH}: {e}"
    )


# ============================================================
# 5. CREATE FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description="Production-style ML API for customer churn prediction",
    version=MODEL_VERSION,
)


# ============================================================
# 5.1 CORS CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# 6. REQUEST SCHEMA
# ============================================================

class CustomerData(BaseModel):

    Gender: str
    Senior_Citizen: str
    Partner: str
    Dependents: str
    Tenure_Months: int = Field(ge=0)

    Phone_Service: str
    Multiple_Lines: str
    Internet_Service: str
    Online_Security: str
    Online_Backup: str
    Device_Protection: str
    Tech_Support: str
    Streaming_TV: str
    Streaming_Movies: str

    Contract: str
    Paperless_Billing: str
    Payment_Method: str

    Monthly_Charges: float = Field(ge=0)
    Total_Charges: float = Field(ge=0)
    CLTV: int = Field(ge=0)


# ============================================================
# 7. HEALTH ENDPOINT
# ============================================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model": "GradientBoostingClassifier",
        "model_loaded": True,
        "model_version": MODEL_VERSION,
    }


# ============================================================
# 8. PREDICTION ENDPOINT
# ============================================================

@app.post("/predict")
def predict_churn(customer: CustomerData):

    global prediction_count, total_latency_ms

    try:

        # ----------------------------------------------------
        # Start measuring inference latency
        # ----------------------------------------------------

        start_time = time.perf_counter()

        # ----------------------------------------------------
        # Convert API input into the exact column names
        # expected by the trained Pipeline.
        # ----------------------------------------------------

        customer_data = pd.DataFrame([
            {
                "Gender": customer.Gender,
                "Senior Citizen": customer.Senior_Citizen,
                "Partner": customer.Partner,
                "Dependents": customer.Dependents,
                "Tenure Months": customer.Tenure_Months,
                "Phone Service": customer.Phone_Service,
                "Multiple Lines": customer.Multiple_Lines,
                "Internet Service": customer.Internet_Service,
                "Online Security": customer.Online_Security,
                "Online Backup": customer.Online_Backup,
                "Device Protection": customer.Device_Protection,
                "Tech Support": customer.Tech_Support,
                "Streaming TV": customer.Streaming_TV,
                "Streaming Movies": customer.Streaming_Movies,
                "Contract": customer.Contract,
                "Paperless Billing": customer.Paperless_Billing,
                "Payment Method": customer.Payment_Method,
                "Monthly Charges": customer.Monthly_Charges,
                "Total Charges": customer.Total_Charges,
                "CLTV": customer.CLTV,
            }
        ])

        # ----------------------------------------------------
        # Make prediction
        # ----------------------------------------------------

        prediction = model.predict(customer_data)[0]

        # ----------------------------------------------------
        # Get probability of churn
        # ----------------------------------------------------

        probability = model.predict_proba(
            customer_data
        )[0][1]

        # ----------------------------------------------------
        # Convert prediction to readable label
        # ----------------------------------------------------

        churn_label = "Yes" if prediction == 1 else "No"

        # ----------------------------------------------------
        # Calculate inference latency
        # ----------------------------------------------------

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        # ----------------------------------------------------
        # Update monitoring metrics
        # ----------------------------------------------------

        prediction_count += 1
        total_latency_ms += latency_ms

        # ----------------------------------------------------
        # API response
        # ----------------------------------------------------

        return {
            "prediction": churn_label,
            "probability": round(
                float(probability),
                4
            ),
            "model_version": MODEL_VERSION,
            "latency_ms": round(
                latency_ms,
                2
            ),
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}",
        )


# ============================================================
# 9. METRICS ENDPOINT
# ============================================================

@app.get("/metrics")
def get_metrics():

    if prediction_count == 0:
        average_latency_ms = 0.0
    else:
        average_latency_ms = (
            total_latency_ms / prediction_count
        )

    return {
        "prediction_count": prediction_count,
        "average_latency_ms": round(
            average_latency_ms,
            2
        ),
    }