
import requests
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Telco Churn Prediction",
    page_icon="📊",
    layout="wide",
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        text-align: center;
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        font-size: 18px;
        margin-bottom: 30px;
    }

    .result-box {
        padding: 25px;
        border-radius: 12px;
        text-align: center;
        margin-top: 20px;
    }

    .churn-result {
        font-size: 32px;
        font-weight: 700;
    }

    .probability {
        font-size: 24px;
        font-weight: 600;
        margin-top: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">Telco Customer Churn Prediction</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">AI-powered customer churn prediction using Gradient Boosting</div>',
    unsafe_allow_html=True,
)


# ============================================================
# API HEALTH CHECK
# ============================================================

try:

    health_response = requests.get(
        f"{API_URL}/health",
        timeout=5,
    )

    if health_response.status_code == 200:

        health_data = health_response.json()

        st.success(
            f"API Connected  •  Model: {health_data.get('model', 'Unknown')}  •  "
            f"Version: {health_data.get('model_version', 'Unknown')}"
        )

    else:

        st.error("API is running but health check failed.")

except requests.exceptions.RequestException:

    st.error(
        "Cannot connect to the FastAPI backend. "
        "Make sure your Docker container is running on port 8000."
    )


st.divider()


# ============================================================
# CUSTOMER INFORMATION
# ============================================================

st.subheader("👤 Customer Information")

col1, col2, col3 = st.columns(3)

with col1:

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"],
    )

    senior_citizen = st.selectbox(
        "Senior Citizen",
        ["No", "Yes"],
    )

    partner = st.selectbox(
        "Partner",
        ["No", "Yes"],
    )

with col2:

    dependents = st.selectbox(
        "Dependents",
        ["No", "Yes"],
    )

    tenure_months = st.number_input(
        "Tenure Months",
        min_value=0,
        max_value=1000,
        value=12,
        step=1,
    )

    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"],
    )

with col3:

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["No", "Yes", "No phone service"],
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"],
    )

    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"],
    )


# ============================================================
# SERVICES
# ============================================================

st.subheader("📡 Services")

col1, col2, col3 = st.columns(3)

with col1:

    online_security = st.selectbox(
        "Online Security",
        ["No", "Yes", "No internet service"],
    )

    online_backup = st.selectbox(
        "Online Backup",
        ["No", "Yes", "No internet service"],
    )

    device_protection = st.selectbox(
        "Device Protection",
        ["No", "Yes", "No internet service"],
    )

with col2:

    tech_support = st.selectbox(
        "Tech Support",
        ["No", "Yes", "No internet service"],
    )

    streaming_tv = st.selectbox(
        "Streaming TV",
        ["No", "Yes", "No internet service"],
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["No", "Yes", "No internet service"],
    )

with col3:

    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"],
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )


# ============================================================
# FINANCIAL INFORMATION
# ============================================================

st.subheader("💰 Financial Information")

col1, col2, col3 = st.columns(3)

with col1:

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=50.0,
        step=1.0,
    )

with col2:

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=500.0,
        step=10.0,
    )

with col3:

    cltv = st.number_input(
        "CLTV",
        min_value=0,
        value=4000,
        step=100,
    )


st.divider()


# ============================================================
# PREDICTION BUTTON
# ============================================================

predict_button = st.button(
    "🔮 Predict Customer Churn",
    type="primary",
    use_container_width=True,
)


# ============================================================
# PREDICTION
# ============================================================

if predict_button:

    customer_data = {

        "Gender": gender,

        "Senior_Citizen": senior_citizen,

        "Partner": partner,

        "Dependents": dependents,

        "Tenure_Months": int(tenure_months),

        "Phone_Service": phone_service,

        "Multiple_Lines": multiple_lines,

        "Internet_Service": internet_service,

        "Online_Security": online_security,

        "Online_Backup": online_backup,

        "Device_Protection": device_protection,

        "Tech_Support": tech_support,

        "Streaming_TV": streaming_tv,

        "Streaming_Movies": streaming_movies,

        "Contract": contract,

        "Paperless_Billing": paperless_billing,

        "Payment_Method": payment_method,

        "Monthly_Charges": float(monthly_charges),

        "Total_Charges": float(total_charges),

        "CLTV": int(cltv),
    }

    with st.spinner("Generating prediction..."):

        try:

            response = requests.post(
                f"{API_URL}/predict",
                json=customer_data,
                timeout=15,
            )

            # ------------------------------------------------
            # API ERROR
            # ------------------------------------------------

            if response.status_code != 200:

                try:

                    error_data = response.json()

                    error_message = error_data.get(
                        "detail",
                        "Prediction request failed.",
                    )

                except Exception:

                    error_message = (
                        f"Prediction request failed "
                        f"with status code {response.status_code}."
                    )

                st.error(error_message)

            else:

                prediction_data = response.json()

                # ------------------------------------------------
                # READ API RESPONSE
                # ------------------------------------------------

                prediction = prediction_data.get(
                    "prediction"
                )

                probability = prediction_data.get(
                    "probability"
                )

                model_version = prediction_data.get(
                    "model_version",
                    "Unknown",
                )

                latency_ms = prediction_data.get(
                    "latency_ms",
                    0,
                )

                # ------------------------------------------------
                # VALIDATE PROBABILITY
                # ------------------------------------------------

                if probability is None:

                    st.error(
                        "The API did not return a probability value."
                    )

                else:

                    probability = float(probability)

                    if probability != probability:

                        st.error(
                            "Invalid probability received from API."
                        )

                    else:

                        probability_percent = probability * 100

                        st.subheader("📊 Prediction Result")

                        # ------------------------------------------------
                        # RESULT
                        # ------------------------------------------------

                        if prediction == "Yes":

                            st.error(
                                f"⚠️ Prediction: {prediction}"
                            )

                        else:

                            st.success(
                                f"✅ Prediction: {prediction}"
                            )

                        # ------------------------------------------------
                        # PROBABILITY
                        # ------------------------------------------------

                        st.metric(
                            "Churn Probability",
                            f"{probability_percent:.2f}%",
                        )

                        st.progress(
                            min(
                                max(
                                    probability,
                                    0.0,
                                ),
                                1.0,
                            )
                        )

                        # ------------------------------------------------
                        # API DETAILS
                        # ------------------------------------------------

                        st.divider()

                        col1, col2 = st.columns(2)

                        with col1:

                            st.info(
                                f"🤖 Model Version: {model_version}"
                            )

                        with col2:

                            st.info(
                                f"⚡ Prediction Latency: "
                                f"{float(latency_ms):.2f} ms"
                            )

        except requests.exceptions.ConnectionError:

            st.error(
                "Unable to connect to the FastAPI API. "
                "Make sure the Docker container is running."
            )

        except requests.exceptions.Timeout:

            st.error(
                "The API request timed out. "
                "Please check whether the backend is running."
            )

        except requests.exceptions.RequestException as e:

            st.error(
                f"API request failed: {str(e)}"
            )

        except Exception as e:

            st.error(
                f"Unexpected error: {str(e)}"
            )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Telco Customer Churn Prediction • "
    "GradientBoostingClassifier • FastAPI + Docker + Streamlit"
)
