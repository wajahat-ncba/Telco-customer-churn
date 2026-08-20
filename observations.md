# Assignment 3 - Observations and Findings

## 1. Project Overview

This project implements an end-to-end Telco Customer Churn prediction system.

The project includes:

* Data preprocessing
* Machine learning model training
* Model evaluation
* Model persistence
* FastAPI deployment
* Input validation
* API monitoring
* Frontend integration
* Docker containerization
* Synthetic data drift simulation

The final deployed model is a `GradientBoostingClassifier`.

## 2. Model Selection

Several classification models were evaluated.

Gradient Boosting was selected as the final model because it provided
strong overall classification performance and a good ROC-AUC score.

Saved model:

`models/gradient_boosting_pipeline.joblib`

Model:

`GradientBoostingClassifier`

## 3. Final Model Performance

The final test performance was:

| Metric    |  Score |
| --------- | -----: |
| Accuracy  | 0.7779 |
| Precision | 0.5631 |
| Recall    | 0.7273 |
| F1-Score  | 0.6348 |
| ROC-AUC   | 0.8502 |

The model performed better on the No Churn class.

The Churn class achieved a recall of approximately 0.73,
meaning the model identified a substantial number of customers
who actually churned.

## 4. Model Persistence

The complete preprocessing and model pipeline was saved using Joblib.

Saved file:

`models/gradient_boosting_pipeline.joblib`

The saved pipeline was successfully loaded again and used for
prediction without retraining.

This ensures consistent preprocessing during deployment.

## 5. FastAPI Deployment

The model was deployed using FastAPI.

Main application:

`app/main.py`

The API provides:

* Health checking
* Churn prediction
* Input validation
* Churn probability
* Model version
* Prediction latency

## 6. Health Endpoint

Endpoint:

`GET /health`

Example response:

```json
{
  "status": "healthy",
  "model": "GradientBoostingClassifier",
  "model_loaded": true,
  "model_version": "1.0.0"
}
```

The endpoint was successfully tested and confirmed that the model
was loaded correctly.

## 7. Prediction Endpoint

Endpoint:

`POST /predict`

The endpoint accepts customer information and returns a churn
prediction.

Example response:

```json
{
  "prediction": "No",
  "probability": 0.2117,
  "model_version": "1.0.0",
  "latency_ms": 27.78
}
```

The API successfully generated customer churn predictions.

## 8. Input Validation

Pydantic was used for API input validation.

Important numerical fields have validation rules:

* Tenure Months >= 0
* Monthly Charges >= 0
* Total Charges >= 0
* CLTV >= 0

This prevents invalid values from being passed to the model.

## 9. API Monitoring

Basic monitoring was implemented.

The API measures prediction latency using `time.perf_counter()`.

A test with five predictions produced:

```json
{
  "prediction_count": 5,
  "average_latency_ms": 37.61
}
```

This demonstrates basic monitoring of prediction volume and latency.

## 10. Frontend

A frontend was created at:

`frontend/index.html`

The frontend communicates with the FastAPI backend.

Example result:

```text
Prediction: Yes
Churn Probability: 68.36%
```

The frontend successfully received and displayed predictions.

## 11. CORS

CORS was configured to allow the local frontend to communicate
with the API.

Allowed origins:

```text
http://127.0.0.1:5500
http://localhost:5500
```

## 12. Docker Deployment

The API was successfully containerized using Docker.

Docker files:

* `Dockerfile`
* `.dockerignore`

The image was built using:

```bash
docker build -t telco-churn-api .
```

The container was started using:

```bash
docker run -d -p 8000:8000 \
--name telco-churn-container \
telco-churn-api
```

The container was verified using:

```bash
docker ps
```

The container was running on port:

`8000`

## 13. Docker Testing

The Dockerized API was successfully tested.

The health endpoint returned:

```json
{
  "status": "healthy",
  "model": "GradientBoostingClassifier",
  "model_loaded": true,
  "model_version": "1.0.0"
}
```

This confirms that the model was correctly included in the Docker
image and loaded by FastAPI.

## 14. Drift Simulation

A synthetic data drift experiment was performed using the Telco
Customer Churn dataset.

Original dataset:

`7043 rows, 33 columns`

Cleaned baseline dataset:

`7032 rows, 20 features`

The same saved model pipeline was used for baseline and drifted data.

## 15. Numerical Drift

The following changes were introduced:

* Monthly Charges increased by approximately 20%.
* A subset of Tenure Months increased by 12 months.

Results:

| Feature         | Baseline Mean | Drifted Mean |  Change |
| --------------- | ------------: | -----------: | ------: |
| Tenure Months   |         32.42 |        36.11 | +11.38% |
| Monthly Charges |         64.80 |        77.76 | +20.00% |
| Total Charges   |       2283.30 |      2283.30 |   0.00% |
| CLTV            |       4401.45 |      4401.45 |   0.00% |

## 16. Categorical Drift

A shift toward Month-to-month contracts was introduced.

| Contract       | Baseline | Drifted |
| -------------- | -------: | ------: |
| Month-to-month |   55.11% |  66.67% |
| Two year       |   23.96% |  17.85% |
| One year       |   20.93% |  15.49% |

Internet Service and Payment Method were not changed.

## 17. Prediction Distribution

The model predictions were compared before and after drift.

| Prediction | Baseline | Drifted |
| ---------- | -------: | ------: |
| No         |   66.64% |  67.12% |
| Yes        |   33.36% |  32.88% |

Baseline predicted churn:

`33.36%`

Drifted predicted churn:

`32.88%`

Change:

`-0.48 percentage points`

The prediction distribution changed only slightly.

## 18. Performance Under Drift

The model was evaluated using the available Churn Label values.

| Metric    | Baseline | Drifted |  Change |
| --------- | -------: | ------: | ------: |
| Accuracy  |   0.7982 |  0.7910 | -0.0073 |
| Precision |   0.5959 |  0.5860 | -0.0100 |
| Recall    |   0.7480 |  0.7277 | -0.0203 |
| F1-Score  |   0.6633 |  0.6492 | -0.0142 |
| ROC-AUC   |   0.8697 |  0.8593 | -0.0104 |

## 19. Drift Interpretation

The synthetic drift caused small changes in model performance.

F1-score decreased from:

`0.6633 → 0.6492`

ROC-AUC decreased from:

`0.8697 → 0.8593`

The predicted churn rate changed only:

`-0.48 percentage points`

Therefore, no substantial model degradation was observed in this
synthetic experiment.

## 20. Important Limitation

The drift was artificially created.

The original Churn Label values were retained as ground truth.

Therefore, the experiment demonstrates how a model can be monitored
under simulated distribution shift.

It does not prove that real production data has drifted.

## 21. Overall Findings

The project successfully demonstrated:

1. Machine learning model training.
2. Model evaluation.
3. Model persistence using Joblib.
4. FastAPI model serving.
5. Pydantic input validation.
6. Prediction probability calculation.
7. API latency monitoring.
8. Prediction count monitoring.
9. Frontend integration.
10. CORS configuration.
11. Docker containerization.
12. Docker API testing.
13. Synthetic numerical drift.
14. Synthetic categorical drift.
15. Prediction distribution comparison.
16. Baseline vs drifted performance comparison.

## 22. Final Conclusion

The Telco Customer Churn model was successfully trained, saved,
deployed, monitored, and containerized.

The FastAPI service successfully generated predictions and exposed
health and prediction endpoints.

The Docker container successfully served the API on port 8000.

The frontend successfully communicated with the API.

The drift experiment showed small changes in prediction distribution
and model performance.

Overall, the project demonstrates a complete machine learning
deployment and monitoring workflow.
