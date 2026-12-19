# Zomato Order Intelligence

An end-to-end data science and machine learning project focused on food delivery intelligence, delivery-time prediction, cancellation-risk analysis, customer segmentation, restaurant recommendations, anomaly detection, data drift, fairness evaluation and customer-support intelligence.

The project covers the complete machine learning lifecycle, from synthetic data generation and statistical analysis to model development, evaluation, API deployment, monitoring and Docker containerization.

---

## Project Overview

Zomato Order Intelligence is an end-to-end machine learning capstone project designed to demonstrate how data science and machine learning can support food delivery operations.

The project is organized into five major parts:

- **Part A:** Data Foundation and Statistical Audit
- **Part B:** Advanced Predictive Modelling
- **Part C:** Customer and Restaurant Intelligence
- **Part D:** Anomaly, Drift and Fairness Analysis
- **Part E:** Support Intelligence, API and Deployment

The system provides predictive insights, customer analytics, restaurant recommendations and operational monitoring through reusable Python modules and a FastAPI application.

### Key Capabilities

- Synthetic food delivery dataset generation.
- Data cleaning, preprocessing and statistical analysis.
- Delivery-time prediction.
- Order cancellation-risk prediction.
- Classical machine learning and neural-network challenger experiments.
- Model comparison and explainability.
- Customer segmentation.
- Hybrid restaurant recommendation.
- Anomaly detection.
- Data drift monitoring.
- City-wise fairness evaluation.
- TF-IDF-based customer-support retrieval.
- FastAPI prediction endpoints.
- Prediction logging and monitoring.
- Docker-based containerization.
- Render cloud deployment.
- Automated testing with Pytest.

---

## Project Structure

```text
zomato-order-intelligence/
│
├── data/
│   ├── processed/
│   ├── orders.csv
│   ├── customers.csv
│   ├── restaurants.csv
│   ├── interactions.csv
│   ├── tickets.csv
│   ├── help_center.json
│   └── golden_set.json
│
├── docs/
│   ├── partB/
│   │   ├── cancellation_business_cost.csv
│   │   ├── cancellation_model_comparison.csv
│   │   ├── cancellation_shap_importance.csv
│   │   ├── cancellation_shap_summary.png
│   │   ├── cancellation_split_ids.csv
│   │   ├── cancellation_threshold_comparison.csv
│   │   ├── cancellation_xgboost_feature_importance.csv
│   │   ├── eta_artifact_hash_report.csv
│   │   ├── eta_order_placement.joblib_comparison.csv
│   │   ├── eta_residuals_by_city.csv
│   │   ├── eta_residuals_by_distance.csv
│   │   ├── eta_scenario_comparison.csv
│   │   ├── eta_updated.joblib_comparison.csv
│   │   ├── neural_cancellation_thresholds.csv
│   │   ├── neural_cancellation_training_history.csv
│   │   ├── neural_challenger_results.csv
│   │   ├── neural_test_ids.csv
│   │   ├── neural_threshold_comparison.csv
│   │   ├── neural_training_history.csv
│   │   └── neural_vs_classical_comparison.csv
│   │
│   ├── anomaly_detection.md
│   ├── customer_segmentation.md
│   ├── decisions.md
│   ├── drift_detection.md
│   ├── eda_summary.md
│   ├── fairness_evaluation.md
│   ├── model_card_cancel_risk.md
│   ├── model_card_eta.md
│   ├── rag_system.md
│   ├── restaurant_recommendation.md
│   ├── partA_data_quality.csv
│   ├── partA_city_delivery_time.png
│   ├── partA_correlation_matrix.png
│   ├── partA_delivery_time_distribution.png
│   └── partA_order_value_distribution.png
│
├── experiments/
│   └── experiment_log.csv
│
├── logs/
├── notebooks/
│
├── models/
│   ├── anomaly_detection.joblib
│   ├── cancel_mlp.pt
│   ├── cancel_pipeline.joblib
│   ├── cancel_threshold.json
│   ├── cancellation_model.joblib
│   ├── customer_segmentation.joblib
│   ├── eta_order_placement.joblib
│   ├── eta_pipeline.joblib
│   ├── eta_updated.joblib
│   ├── neural_cancellation.joblib
│   ├── neural_cancellation.pt
│   ├── neural_cancellation_preprocessor.joblib
│   ├── neural_eta_scenario_a.joblib
│   ├── neural_eta_scenario_b.joblib
│   └── restaurant_recommendation.joblib
│
├── reports/
│   ├── eta_advanced/
│   │   ├── eta_advanced_experiments.md
│   │   ├── eta_advanced_model_comparison.csv
│   │   ├── eta_cross_validation.csv
│   │   ├── experiment_log.json
│   │   ├── hyperparameter_search.json
│   │   ├── random_forest_oob.csv
│   │   └── xgboost_early_stopping.json
│   ├── partA_data_audit.md
│   ├── partB_cancel_risk.md
│   ├── partB_eta_artifact_audit.md
│   ├── partB_eta_model.md
│   └── partB_neural_challenger.md
│
├── scripts/
│   ├── eta_advanced_experiments.py
│   ├── eta_artifact_audit.py
│   ├── partB_cancel.py
│   ├── partB_eta.py
│   └── partB_neural.py
│
├── src/
│   ├── anomaly_detection.py
│   ├── api.py
│   ├── build_features.py
│   ├── cleaning.py
│   ├── customer_segmentation.py
│   ├── data_generator.py
│   ├── drift.py
│   ├── eda.py
│   ├── evaluate_support_answers.py
│   ├── fairness_evaluation.py
│   ├── features.py
│   ├── monitoring.py
│   ├── neural_challenger.py
│   ├── partb_split.py
│   ├── recommendation.py
│   ├── split_data.py
│   ├── statistical_tests.py
│   ├── support_answer.py
│   ├── support_rag.py
│   ├── train_cancellation.py
│   └── train_eta.py
│
├── tests/
│   ├── test_anomaly_detection.py
│   ├── test_api.py
│   ├── test_data.py
│   ├── test_drift.py
│   ├── test_fairness.py
│   ├── test_monitoring.py
│   └── test_support_rag.py
│
├── .dockerignore
├── .gitignore
├── .gitkeep
├── .python-version
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-lock.txt
└── readme.md
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.12 |
| Data Processing | Pandas, NumPy |
| Statistical Analysis | SciPy |
| Data Visualization | Matplotlib |
| Machine Learning | Scikit-learn |
| Gradient Boosting | XGBoost |
| Imbalanced Learning | Imbalanced-learn |
| Explainable AI | SHAP |
| Deep Learning | PyTorch |
| Model Persistence | Joblib |
| API Development | FastAPI, Pydantic |
| API Server | Uvicorn |
| Testing | Pytest |
| Containerization | Docker, Docker Compose |
| Deployment | Render |
| Version Control | Git, GitHub |

---

# Part A — Data Foundation and Statistical Audit

## 1. Dataset Overview

The project uses a deterministic synthetic Zomato-style food delivery dataset.

- Original records: 12,400
- Duplicate records introduced: 400
- Records after duplicate removal: 12,000
- Original missing cells: 1,491
- Dataset generation seed: 2026

The dataset contains order information, customer information, restaurant information, interactions and customer-support records.

## 2. Data Cleaning and Preprocessing

The preprocessing workflow includes:

- Exact duplicate identification and removal.
- Missing-value analysis.
- String and categorical standardization.
- Date and currency conversion.
- Invalid-value checks.
- Feature preparation.
- Train-test separation.
- Train-only missing-value imputation.

The preprocessing workflow is designed to avoid information leakage from the test dataset.

## 3. Exploratory Data Analysis

EDA examines:

- Order-value distribution.
- Delivery-time distribution.
- City-wise delivery patterns.
- Payment-mode distribution.
- Weather-related delivery patterns.
- Cancellation behaviour.
- Relationships between numerical features.

Visualizations and findings are documented in `docs/eda_summary.md`.

## 4. Statistical Analysis

Statistical analysis is included to investigate patterns and relationships in the dataset.

Detailed results are maintained in the Part A audit report and related analysis outputs.

---

# Part B — Advanced Predictive Modelling

## 1. Delivery-Time Prediction

The ETA prediction component estimates delivery duration using operational and contextual features.

### Features

- Distance.
- Average preparation time.
- Weather.
- City.
- Order hour.
- Peak-hour indicator.
- Number of items.
- Order day.
- Weekend indicator.
- Order month.
- Time of day.

### Model Development

The project includes classical machine learning experiments, model comparisons and additional neural-network challenger experiments.

Model performance, validation and artifact comparisons are documented in the Part B reports.

Production ETA artifact:

`models/eta_order_placement.joblib`

## 2. Cancellation-Risk Prediction

The cancellation model estimates the probability that an order will be cancelled.

### Features

- City.
- Number of items.
- Order value.
- Distance.
- Weather.
- Payment mode.
- Promotional usage.
- Order hour.
- Order day.
- Weekend indicator.
- Order month.
- Time of day.

### Model Development

The cancellation workflow includes:

- Logistic regression.
- Model evaluation.
- Threshold comparison.
- Imbalanced-class analysis.
- Business-cost analysis.
- Feature importance.
- SHAP explainability.
- Neural-network challenger experiments.

Production cancellation artifact:

`models/cancellation_model.joblib`

## 3. Advanced Model Experiments

Additional experiments evaluate alternative model configurations and modelling approaches.

These include:

- XGBoost experiments.
- Hyperparameter search.
- Cross-validation.
- Early-stopping experiments.
- Neural cancellation challenger.
- ETA scenario comparisons.
- Model artifact consistency checks.

Experimental results are maintained in `reports/`, `docs/partB/` and `experiments/`.

## 4. Model Explainability

SHAP-based analysis is used to investigate feature contributions to cancellation predictions.

The goal is to improve model interpretability and understand the factors associated with model outputs.

## 5. Model Documentation

Model cards and evaluation reports are maintained in:

- `docs/model_card_eta.md`
- `docs/model_card_cancel_risk.md`
- `reports/partB_eta_model.md`
- `reports/partB_cancel_risk.md`
- `reports/partB_neural_challenger.md`

---

# Part C — Customer and Restaurant Intelligence

## 1. Customer Segmentation

K-Means clustering is used to identify customer groups based on behavioural features.

The project evaluates clustering quality and documents the selected segmentation approach.

- Number of clusters: 3
- Silhouette score: 0.7057

Documentation:

`docs/customer_segmentation.md`

## 2. Restaurant Recommendation

A hybrid recommendation system combines collaborative filtering and content-based filtering.

### Recommendation Approach

- Collaborative filtering weight: 0.90
- Content-based filtering weight: 0.10
- Recommendation count: Top 5

### Dataset Coverage

- Users: 2,996
- Restaurants: 80
- Interactions: 19,694

Documentation:

`docs/restaurant_recommendation.md`

---

# Part D — Anomaly, Drift and Fairness Analysis

## 1. Anomaly Detection

Isolation Forest is used to identify unusual order records.

### Evaluation Summary

- Processed records: 11,975
- Detected anomalies: 120

The component supports operational data-quality investigation.

Documentation:

`docs/anomaly_detection.md`

## 2. Data Drift Detection

Drift analysis evaluates changes in feature distributions.

The documented analysis includes:

- Reference and comparison datasets.
- Feature-level drift checks.
- Drifted feature identification.
- Interpretation of potential distribution changes.

The evaluated split contains:

- Reference records: 9,580
- Comparison records: 2,395
- Features evaluated: 14
- Drifted features: 3

Documentation:

`docs/drift_detection.md`

## 3. Fairness Evaluation

The fairness component evaluates model behaviour across different cities.

The analysis includes city-level evaluation and comparison of prediction outcomes.

Documentation:

`docs/fairness_evaluation.md`

## 4. Prediction Monitoring

The FastAPI application logs successful ETA and cancellation predictions.

Prediction logs are written to:

`logs/prediction_logs.jsonl`

The monitoring module supports prediction summaries and model-level monitoring.

---

# Part E — Support Intelligence and Deployment

## 1. Customer-Support Retrieval

The support intelligence component uses TF-IDF vectorization and cosine similarity to retrieve relevant help-centre information.

This is a retrieval-based system, not a generative LLM application.

### Evaluation Dataset

- Help-centre documents: 18
- Golden evaluation queries: 16

### Evaluation Results

| Metric | Result |
|---|---:|
| Hit@1 | 1.00 |
| Hit@3 | 1.00 |
| MRR | 1.00 |

Documentation:

`docs/rag_system.md`

## 2. FastAPI Application

The project exposes prediction functionality through FastAPI.

### Available Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Health check |
| POST | `/predict/eta` | Delivery-time prediction |
| POST | `/predict/cancellation` | Cancellation-risk prediction |

### Run Locally

```powershell
uvicorn src.api:app --reload
```

### API Documentation

Open:

`http://127.0.0.1:8000/docs`

### Health Check

`http://127.0.0.1:8000/health`

## 3. Production Model Artifacts

The production API loads the following model artifacts:

| Component | Artifact |
|---|---|
| ETA Prediction | `models/eta_order_placement.joblib` |
| Cancellation Prediction | `models/cancellation_model.joblib` |

Other model artifacts are maintained for experimental comparison and evaluation. They are not automatically loaded by the production API.

---

# Docker Containerization

The application supports local containerized deployment using Docker and Docker Compose.

## Prerequisites

- Docker Desktop installed.
- Docker Engine running.
- Docker Compose available.

## 1. Build Docker Image

```powershell
docker compose build
```

## 2. Start the Application

```powershell
docker compose up -d
```

## 3. Verify Container Status

```powershell
docker compose ps
```

## 4. Verify API Health

Open:

`http://localhost:8000/health`

## 5. Open API Documentation

`http://localhost:8000/docs`

## 6. View Container Logs

```powershell
docker compose logs -f
```

## 7. Stop the Application

```powershell
docker compose down
```

### Docker Configuration

| File | Purpose |
|---|---|
| `Dockerfile` | Builds the API container image |
| `.dockerignore` | Excludes unnecessary files from the build context |
| `docker-compose.yml` | Configures container execution and port mapping |

The Docker container uses the production ETA and cancellation model artifacts.

---

# Live Deployment

The FastAPI application is deployed on Render.

### Live API

https://zomato-order-intelligence.onrender.com

### API Documentation

https://zomato-order-intelligence.onrender.com/docs

### Health Check

https://zomato-order-intelligence.onrender.com/health

## Deployment Verification

The following endpoints have been successfully verified:

| Endpoint | Verification |
|---|---|
| `GET /health` | Passed |
| `POST /predict/eta` | Passed |
| `POST /predict/cancellation` | Passed |

**Deployment Platform:** Render

**Application Server:** Uvicorn

**API Framework:** FastAPI

Note: The deployed application uses synthetic educational data. Successful API responses do not establish real-world model performance. Free hosting services may experience cold starts after periods of inactivity.

---

# Testing

The project includes automated tests covering the major application components.

## Run Complete Test Suite

```powershell
python -m pytest -q
```

## Run Tests with Detailed Output

```powershell
python -m pytest tests/ -v
```

## Individual Test Modules

### API Tests

```powershell
python -m pytest tests/test_api.py -v
```

### Data Validation Tests

```powershell
python -m pytest tests/test_data.py -v
```

### Anomaly Detection Tests

```powershell
python -m pytest tests/test_anomaly_detection.py -v
```

### Drift Analysis Tests

```powershell
python -m pytest tests/test_drift.py -v
```

### Fairness Evaluation Tests

```powershell
python -m pytest tests/test_fairness.py -v
```

### Monitoring Tests

```powershell
python -m pytest tests/test_monitoring.py -v
```

### Support Retrieval Tests

```powershell
python -m pytest tests/test_support_rag.py -v
```

## Code Compilation Check

```powershell
python -m compileall -q src tests scripts
```

## Docker Configuration Check

```powershell
docker compose config -q
```

### Latest Verified Test Result

**62 tests passed.**

A Starlette/httpx TestClient deprecation warning was reported during the verified run. It did not cause test failures.

---

# Installation and Setup

## Requirements

- Python 3.12
- Git
- pip
- Docker Desktop (for containerized deployment)

## 1. Clone Repository

```powershell
git clone https://github.com/iahmad615/zomato-order-intelligence.git
```

## 2. Navigate to Project

```powershell
cd zomato-order-intelligence
```

## 3. Create Virtual Environment

```powershell
python -m venv .venv
```

## 4. Activate Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

## 5. Install Dependencies

For standard development:

```powershell
python -m pip install -r requirements.txt
```

For the locked environment:

```powershell
python -m pip install -r requirements-lock.txt
```

## 6. Run API

```powershell
uvicorn src.api:app --reload
```

---

# Generated Outputs

The project generates several output types:

- Cleaned and processed datasets.
- Train-test datasets.
- Model artifacts.
- Statistical analysis reports.
- Model comparison reports.
- SHAP explainability outputs.
- EDA visualizations.
- Customer segmentation artifacts.
- Restaurant recommendation artifacts.
- Anomaly detection results.
- Drift analysis reports.
- Fairness evaluation reports.
- Prediction monitoring logs.

Generated outputs are organized across `data/processed/`, `models/`, `docs/`, `reports/`, `experiments/` and `logs/`.

---

# Documentation

Detailed component documentation is available in the `docs/` directory.

| Documentation | Description |
|---|---|
| `eda_summary.md` | Exploratory data analysis |
| `model_card_eta.md` | ETA model documentation |
| `model_card_cancel_risk.md` | Cancellation model documentation |
| `customer_segmentation.md` | Customer clustering |
| `restaurant_recommendation.md` | Hybrid recommendation system |
| `anomaly_detection.md` | Anomaly detection |
| `drift_detection.md` | Data drift analysis |
| `fairness_evaluation.md` | City-wise fairness evaluation |
| `rag_system.md` | Customer-support retrieval |
| `decisions.md` | Project design decisions |

Additional Part A and Part B reports are available in `reports/` and `docs/partB/`.

---

# Limitations

- The project uses synthetic educational data rather than actual Zomato operational records.
- Model performance on synthetic data does not guarantee performance on real-world data.
- Customer segmentation and recommendation results depend on the generated dataset and its assumptions.
- The support retrieval component uses TF-IDF and cosine similarity rather than generative LLM embeddings.
- Experimental models are maintained separately from production API artifacts.
- Prediction monitoring currently focuses on application-level prediction logging and summaries.
- Fairness and drift results should be interpreted within the limitations of the synthetic dataset.

---

# Project Status

The Zomato Order Intelligence project brings together the major stages of a machine learning lifecycle:

- Data generation and statistical auditing.
- Data cleaning and preprocessing.
- Predictive modelling and evaluation.
- Advanced modelling experiments.
- Model explainability.
- Customer segmentation and recommendation.
- Anomaly and drift detection.
- Fairness evaluation.
- Customer-support retrieval.
- API development.
- Prediction monitoring.
- Automated testing.
- Docker containerization.
- Cloud deployment.

**Latest verified automated test suite: 62 passed.**

**Deployment:** Render

**Containerization:** Docker and Docker Compose

**API Framework:** FastAPI

---

# Author

Developed as a Zomato Order Intelligence capstone project.

GitHub Repository:

https://github.com/iahmad615/zomato-order-intelligence