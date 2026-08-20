# Telco Customer Churn Prediction API

## 1. Project Overview

This project implements an end-to-end machine learning system for
Telco Customer Churn prediction.

The project covers:

* Data preprocessing
* Machine learning model training
* Model evaluation
* Model persistence
* FastAPI deployment
* API input validation
* API monitoring
* Frontend integration
* Docker containerization
* Synthetic data drift simulation
* Baseline vs drifted performance comparison

The final deployed model is a `GradientBoostingClassifier`.

---

## 2. Project Structure

```text
Assignment_3/
│
├── app/
│   └── main.py
│
├── data/
│   └── Telco_customer_churn.xlsx
│
├── frontend/
│   └── index.html
│
├── models/
│   ├── gradient_boosting_pipeline.joblib
│   └── metrics.json
│
├── src/
│   ├── train.py
│   ├── test_saved_model.py
│   └── drift_simulation.py
│
├── .dockerignore
├── Dockerfile
├── observations.md
├── README.md
└── requirements.txt
```

---

## 3. Dataset

The project uses the Telco Customer Churn dataset.

Original dataset:

* 7043 rows
* 33 columns

After cleaning and selecting the required features:

* 7032 rows
* 20 model features

Target variable:

`Churn Label`

The target represents whether a customer churned.

### Numerical Features

* Tenure Months
* Monthly Charges
* Total Charges
* CLTV

### Categorical Features

* Gender
* Senior Citizen
* Partner
* Dependents
* Phone Service
* Multiple Lines
* Internet Service
* Online Security
* Online Backup
* Device Protection
* Tech Support
* Streaming TV
* Streaming Movies
* Contract
* Paperless Billing
* Payment Method

---

## 4. Data Preprocessing

The dataset was cleaned before model training.

The preprocessing workflow included:

1. Loading the dataset.
2. Inspecting the data.
3. Handling missing values.
4. Converting numerical columns.
5. Selecting relevant features.
6. Separating features and target.
7. Encoding categorical variables.
8. Processing numerical variables.
9. Splitting the data.
10. Training the machine learning pipeline.

The preprocessing steps are included in the saved model pipeline.

---

## 5. Machine Learning Model

Several classification models were evaluated during development.

The final model selected for deployment was:

`GradientBoostingClassifier`

The model was selected because it provided strong overall
classification performance and a good ROC-AUC score.

---

## 6. Final Model Performance

The final test performance was:

| Metric    |  Score |
| --------- | -----: |
| Accuracy  | 0.7779 |
| Precision | 0.5631 |
| Recall    | 0.7273 |
| F1-Score  | 0.6348 |
| ROC-AUC   | 0.8502 |

The model showed stronger performance for the No Churn class while
maintaining useful recall for the Churn class.

---

## 7. Model Pipeline

The preprocessing and model are stored together in a Scikit-learn
pipeline.

This provides:

* Consistent preprocessing
* Reproducible inference
* Reduced data leakage risk
* Easier deployment
* Easier model persistence

The saved pipeline is:

```text
models/gradient_boosting_pipeline.joblib
```

---

## 8. Model Persistence

The trained pipeline was saved using Joblib.

Saved model:

```text
models/gradient_boosting_pipeline.joblib
```

The saved model can be loaded without retraining.

The same pipeline is used by the FastAPI application.

Model version:

```text
1.0.0
```

---

## 9. FastAPI Application

The FastAPI application is located at:

```text
app/main.py
```

The API loads the saved model when the application starts.

The API provides:

* Health endpoint
* Prediction endpoint
* Input validation
* Churn probability
* Model version
* Prediction latency

---

## 10. Health Endpoint

Endpoint:

```text
GET /health
```

Example response:

```json
{
  "status": "healthy",
  "model": "GradientBoostingClassifier",
  "model_loaded": true,
  "model_version": "1.0.0"
}
```

The endpoint confirms that the API is running and that the model
has been loaded successfully.

---

## 11. Prediction Endpoint

Endpoint:

```text
POST /predict
```

The endpoint accepts customer information and returns the predicted
churn result.

Example response:

```json
{
  "prediction": "No",
  "probability": 0.2117,
  "model_version": "1.0.0",
  "latency_ms": 27.78
}
```

The response contains:

* Prediction
* Churn probability
* Model version
* Inference latency

---

## 12. Input Validation

The API uses Pydantic for request validation.

Important numerical fields include:

* `Tenure_Months >= 0`
* `Monthly_Charges >= 0`
* `Total_Charges >= 0`
* `CLTV >= 0`

Invalid values are rejected before they reach the model.

---

## 13. API Monitoring

Basic monitoring was implemented.

The API measures inference latency using:

```python
time.perf_counter()
```

A five-prediction test produced:

```json
{
  "prediction_count": 5,
  "average_latency_ms": 37.61
}
```

This provides basic monitoring of prediction volume and response
performance.

---

## 14. Running the API Locally

Activate the virtual environment:

```bash
source ~/Desktop/Ml_Trainee/.venv/bin/activate
```

Navigate to the project:

```bash
cd ~/Desktop/Ml_Trainee/Assignment_3
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start FastAPI:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

API:

```text
http://127.0.0.1:8000
```

---

## 15. Swagger Documentation

FastAPI provides interactive API documentation.

Open:

```text
http://127.0.0.1:8000/docs
```

The Swagger interface can be used to test:

* `/health`
* `/predict`

---

## 16. Frontend

The frontend is located at:

```text
frontend/index.html
```

The frontend communicates with the FastAPI backend.

Run the frontend using:

```bash
python -m http.server 5500 --directory frontend
```

Open:

```text
http://127.0.0.1:5500
```

Example prediction:

```text
Prediction: Yes
Churn Probability: 68.36%
```

---

## 17. CORS Configuration

CORS is configured in the FastAPI application.

Allowed local frontend origins:

```text
http://127.0.0.1:5500
http://localhost:5500
```

This allows the frontend to communicate with the API.

---

## 18. Docker Deployment

The application is containerized using Docker.

Docker files:

```text
Dockerfile
.dockerignore
```

Build the Docker image:

```bash
docker build -t telco-churn-api .
```

Run the container:

```bash
docker run -d \
  -p 8000:8000 \
  --name telco-churn-container \
  telco-churn-api
```

Check the container:

```bash
docker ps
```

The expected container name is:

```text
telco-churn-container
```

The API is exposed on:

```text
0.0.0.0:8000
```

---

## 19. Docker Testing

The Dockerized API was successfully tested.

Health endpoint:

```text
http://127.0.0.1:8000/health
```

Swagger:

```text
http://127.0.0.1:8000/docs
```

The container successfully loaded the saved model and served
predictions.

---

## 20. Docker Container Management

Stop the container:

```bash
docker stop telco-churn-container
```

Remove the container:

```bash
docker rm telco-churn-container
```

Force remove:

```bash
docker rm -f telco-churn-container
```

Check running containers:

```bash
docker ps
```

---

## 21. Saved Model Testing

The saved model can be tested using:

```bash
python src/test_saved_model.py
```

This verifies that the saved Joblib pipeline can be loaded and
used for inference.

---

## 22. Drift Simulation

The project includes synthetic data drift simulation.

The script is:

```text
src/drift_simulation.py
```

Run it using:

```bash
python src/drift_simulation.py
```

The experiment compares:

1. Baseline feature distributions.
2. Drifted feature distributions.
3. Baseline predictions.
4. Drifted predictions.
5. Baseline performance.
6. Drifted performance.

---

## 23. Numerical Drift

The simulation introduced:

* Approximately 20% increase in Monthly Charges.
* A 12-month increase for a subset of Tenure Months.

Results:

| Feature         | Baseline Mean | Drifted Mean |
| --------------- | ------------: | -----------: |
| Tenure Months   |         32.42 |        36.11 |
| Monthly Charges |         64.80 |        77.76 |
| Total Charges   |       2283.30 |      2283.30 |
| CLTV            |       4401.45 |      4401.45 |

---

## 24. Categorical Drift

A shift toward Month-to-month contracts was introduced.

| Contract       | Baseline | Drifted |
| -------------- | -------: | ------: |
| Month-to-month |   55.11% |  66.67% |
| Two year       |   23.96% |  17.85% |
| One year       |   20.93% |  15.49% |

Internet Service and Payment Method were not changed.

---

## 25. Prediction Distribution

Baseline predicted churn:

```text
33.36%
```

Drifted predicted churn:

```text
32.88%
```

Change:

```text
-0.48 percentage points
```

Prediction distribution:

| Prediction | Baseline | Drifted |
| ---------- | -------: | ------: |
| No         |   66.64% |  67.12% |
| Yes        |   33.36% |  32.88% |

The change in prediction distribution was small.

---

## 26. Performance Under Drift

The model performance comparison was:

| Metric    | Baseline | Drifted |  Change |
| --------- | -------: | ------: | ------: |
| Accuracy  |   0.7982 |  0.7910 | -0.0073 |
| Precision |   0.5959 |  0.5860 | -0.0100 |
| Recall    |   0.7480 |  0.7277 | -0.0203 |
| F1-Score  |   0.6633 |  0.6492 | -0.0142 |
| ROC-AUC   |   0.8697 |  0.8593 | -0.0104 |

The model experienced a small performance decrease after the
synthetic drift.

---

## 27. Drift Interpretation

The simulated drift affected:

* Monthly Charges
* Tenure Months
* Contract distribution

However, the prediction distribution changed only slightly.

The F1-score decreased from:

```text
0.6633 → 0.6492
```

ROC-AUC decreased from:

```text
0.8697 → 0.8593
```

No substantial model degradation was observed in this simulation.

---

## 28. Important Limitation

The drifted data was synthetically generated.

The original Churn Label values were retained as ground truth.

Therefore, this experiment demonstrates how distribution shift can
be monitored.

It does not prove that real production data has drifted.

It also does not guarantee the same performance changes in a real
production environment.

---

## 29. Project Deliverables

The project contains:

* Trained model pipeline
* Saved Joblib model
* Model metrics
* FastAPI application
* Pydantic validation
* API monitoring
* Frontend
* Dockerfile
* Docker image
* Saved model testing script
* Drift simulation script
* Observations document
* README documentation

---

## 30. Final Conclusion

This project demonstrates a complete machine learning deployment
workflow for Telco Customer Churn prediction.

The workflow includes:

1. Data preprocessing.
2. Model training.
3. Model evaluation.
4. Model persistence.
5. FastAPI deployment.
6. Input validation.
7. API monitoring.
8. Frontend integration.
9. Docker containerization.
10. Synthetic drift simulation.
11. Performance comparison.

The final Gradient Boosting model was successfully saved and
deployed through FastAPI.

The API successfully generated churn predictions and reported
prediction probability and latency.

The Docker container successfully served the API on port 8000.

The drift experiment demonstrated that synthetic changes in customer
data produced only small changes in model predictions and performance.

Overall, the project demonstrates how a machine learning model can be
trained, deployed, monitored, containerized, and evaluated under
simulated data distribution changes.
