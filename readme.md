# Zomato Order Intelligence

An end-to-end Machine Learning and MLOps capstone project focused on food delivery order intelligence.

This project uses a synthetic food delivery dataset to explore, build, evaluate, and integrate machine learning systems for operational decision-making.

## Project Overview

The system brings together multiple machine learning and data engineering components:

- Exploratory Data Analysis (EDA)
- Data cleaning and feature engineering
- Delivery time (ETA) prediction
- Order cancellation risk prediction
- Customer segmentation
- Restaurant recommendation
- Anomaly detection
- Data drift analysis
- City-wise fairness evaluation
- Retrieval-Augmented Generation (RAG) for customer support
- FastAPI-based prediction services
- Prediction monitoring and JSONL logging
- Automated testing

**Note:** This is an educational capstone project using synthetic data. It is not an official Zomato product and does not use live Zomato customer or operational data.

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
│   ├── anomaly_detection.md
│   ├── customer_segmentation.md
│   ├── decisions.md
│   ├── drift_detection.md
│   ├── eda_summary.md
│   ├── fairness_evaluation.md
│   ├── model_card_cancel_risk.md
│   ├── model_card_eta.md
│   ├── rag_system.md
│   └── restaurant_recommendation.md
│
├── models/
│   ├── anomaly_detection.joblib
│   ├── cancellation_model.joblib
│   ├── customer_segmentation.joblib
│   ├── eta_order_placement.joblib
│   ├── eta_updated.joblib
│   └── restaurant_recommendation.joblib
│
├── src/
│   ├── anomaly_detection.py
│   ├── api.py
│   ├── build_features.py
│   ├── customer_segmentation.py
│   ├── data_generator.py
│   ├── drift.py
│   ├── eda.py
│   ├── evaluate_support_answers.py
│   ├── fairness_evaluation.py
│   ├── monitoring.py
│   ├── recommendation.py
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
├── logs/
├── notebooks/
├── .gitignore
├── .python-version
├── requirements.txt
├── requirements-lock.txt
└── readme.md
```

## Technology Stack

- **Language:** Python 3.12
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Statistical Analysis:** SciPy
- **Visualization:** Matplotlib
- **Model Persistence:** Joblib
- **API Development:** FastAPI, Pydantic
- **API Server:** Uvicorn
- **Testing:** Pytest, HTTPX
- **Version Control:** Git and GitHub
- **Deployment:** Render

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/iahmad615/zomato-order-intelligence.git
```

### 2. Navigate to the project directory

```bash
cd zomato-order-intelligence
```

### 3. Create a virtual environment

```powershell
python -m venv .venv
```

### 4. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

Install the project's required packages:

```powershell
python -m pip install -r requirements.txt
```

For a reproducible installation using recorded package versions:

```powershell
python -m pip install -r requirements-lock.txt
```

### 6. Verify installation

```powershell
python -m pip check
```

## Machine Learning Components

### 1. Exploratory Data Analysis

EDA explores the generated order dataset through statistical summaries, data quality checks, and visualizations.

### 2. Data Cleaning and Feature Engineering

The data pipeline handles:

- Duplicate records
- Missing values
- Invalid values
- City name standardization
- Feature creation
- Data validation

### 3. ETA Prediction

The ETA prediction system estimates food delivery time using order, restaurant, and delivery-related features.

### 4. Cancellation Risk Prediction

The cancellation model estimates the probability of an order being cancelled using order-related features.

### 5. Customer Segmentation

K-Means clustering identifies customer groups based on ordering behavior and purchasing patterns.

### 6. Restaurant Recommendation

A hybrid recommendation approach combines collaborative filtering and content-based preferences to generate restaurant recommendations.

### 7. Anomaly Detection

The anomaly detection component uses an Isolation Forest pipeline to identify unusual patterns in the historical order dataset.

It generates anomaly scores, labels, and a report for offline analysis. It is not currently a real-time anomaly detection service.

### 8. Data Drift Analysis

The drift module compares chronological reference and current portions of the historical dataset using statistical tests.

It applies the Kolmogorov-Smirnov test for numerical features and Chi-Square testing for categorical features, followed by Benjamini-Hochberg multiple-testing correction.

The module generates an offline drift report. It does not currently monitor live prediction traffic.

### 9. Fairness Evaluation

The fairness evaluation module compares cancellation model performance across five city groups:

- Bengaluru
- Delhi
- Hyderabad
- Mumbai
- Pune

Evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1-score
- False Positive Rate
- False Negative Rate

Performance differences across cities are reported for analysis. These differences should not be interpreted as definitive proof of bias without further investigation.

### 10. Customer Support RAG

The Retrieval-Augmented Generation system retrieves relevant information from a synthetic customer support knowledge base to support customer query answering.

## Prediction Monitoring

The monitoring module validates model predictions and records prediction events in JSONL format.

It supports:

- Prediction validation
- ETA prediction checks
- Cancellation label validation
- JSON-safe input and output logging
- Monitoring summaries

The FastAPI prediction endpoints are connected to the logging module.

## FastAPI Application

The project provides a FastAPI application for serving machine learning predictions.

### Start the API

Run from the project root:

```powershell
python -m uvicorn src.api:app --reload --port 8000
```

### API Documentation

After starting the API, open:

- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Health check |
| POST | `/predict/eta` | Delivery time prediction |
| POST | `/predict/cancellation` | Cancellation risk prediction |

## Live Deployment

The Zomato Order Intelligence API is deployed on Render.

- **Live API:** https://zomato-order-intelligence.onrender.com
- **Swagger Documentation:** https://zomato-order-intelligence.onrender.com/docs
- **OpenAPI Schema:** https://zomato-order-intelligence.onrender.com/openapi.json
- **Health Check:** https://zomato-order-intelligence.onrender.com/health

### Deployment Verification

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

## Testing

Run the complete automated test suite:

```powershell
python -m pytest tests/ -v
```

### Individual Test Modules

**API tests**

```powershell
python -m pytest tests/test_api.py -v
```

**Data validation tests**

```powershell
python -m pytest tests/test_data.py -v
```

**Support RAG tests**

```powershell
python -m pytest tests/test_support_rag.py -v
```

**Anomaly detection tests**

```powershell
python -m pytest tests/test_anomaly_detection.py -v
```

**Drift analysis tests**

```powershell
python -m pytest tests/test_drift.py -v
```

**Fairness evaluation tests**

```powershell
python -m pytest tests/test_fairness.py -v
```

**Monitoring tests**

```powershell
python -m pytest tests/test_monitoring.py -v
```

### Code Compilation Check

```powershell
python -m compileall -q src tests
```

## Generated Outputs

The project generates several outputs, including:

- Cleaned order datasets
- EDA visualizations and summaries
- Trained machine learning models
- Customer segmentation reports
- Recommendation evaluation results
- Anomaly detection reports
- Data drift reports
- City-wise fairness reports
- RAG evaluation results
- Prediction monitoring logs

## Documentation

Detailed project documentation is available in the `docs/` directory.

Important documents include:

- [Exploratory Data Analysis](docs/eda_summary.md)
- [ETA Model Card](docs/model_card_eta.md)
- [Cancellation Risk Model Card](docs/model_card_cancel_risk.md)
- [Customer Segmentation](docs/customer_segmentation.md)
- [Restaurant Recommendation](docs/restaurant_recommendation.md)
- [Anomaly Detection](docs/anomaly_detection.md)
- [Data Drift Detection](docs/drift_detection.md)
- [Fairness Evaluation](docs/fairness_evaluation.md)
- [Customer Support RAG](docs/rag_system.md)
- [Project Decisions](docs/decisions.md)

## Limitations

- The dataset is synthetic and intended for educational purposes.
- Model performance on synthetic data may not represent real-world performance.
- The project does not connect to live Zomato systems.
- Anomaly detection and drift analysis currently operate on historical datasets rather than continuous production streams.
- Fairness metrics can vary across cities and require further investigation before drawing conclusions about bias.
- Prediction logs provide basic monitoring, not a complete production observability system.
- Production deployment would require real operational data, security controls, privacy safeguards, continuous monitoring, and further validation.

## Project Status

The project integrates data processing, multiple machine learning components, model evaluation, offline monitoring and fairness analysis, customer support RAG, prediction logging, API development, automated testing, and cloud deployment.

It is an educational end-to-end Machine Learning and MLOps capstone project.

## Author

**Project by:** I Ahmad

**GitHub:** https://github.com/iahmad615
