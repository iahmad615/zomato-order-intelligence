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
- Data drift monitoring
- Fairness evaluation
- Retrieval-Augmented Generation (RAG) for customer support
- FastAPI-based prediction services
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
│   ├── test_api.py
│   ├── test_data.py
│   └── test_support_rag.py
│
├── logs/
├── notebooks/
├── config.yaml
├── requirements.txt
└── readme.md
```

## Technology Stack

- Python 3.12
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Joblib
- FastAPI
- Pydantic
- Uvicorn
- Pytest
- HTTPX

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/iahmad615/zomato-order-intelligence.git

cd zomato-order-intelligence
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv

.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Verify installation

```powershell
python -m pip check
```

## Machine Learning Components

### 1. ETA Prediction

Predicts estimated food delivery time using order, restaurant preparation, weather, and other operational features.

Model documentation: `docs/model_card_eta.md`

### 2. Cancellation Risk Prediction

Estimates the probability of an order being cancelled using order characteristics and a classification pipeline.

Model documentation: `docs/model_card_cancel_risk.md`

### 3. Customer Segmentation

Uses clustering to identify customer groups based on purchasing and ordering behaviour.

Documentation: `docs/customer_segmentation.md`

### 4. Restaurant Recommendation

Implements collaborative and content-based recommendation techniques to suggest restaurants.

Documentation: `docs/restaurant_recommendation.md`

### 5. Anomaly Detection

Identifies unusual patterns in food delivery order data.

Documentation: `docs/anomaly_detection.md`

### 6. Data Drift Monitoring

Evaluates changes in data distributions using statistical techniques.

Documentation: `docs/drift_detection.md`

### 7. Fairness Evaluation

Examines model performance across city-based groups.

Documentation: `docs/fairness_evaluation.md`

### 8. Customer Support RAG

Retrieves relevant policy information and generates support answers using a knowledge base.

Documentation: `docs/rag_system.md`

## Running the API

The project provides a FastAPI application for machine learning predictions.

Start the API from the repository root:

```powershell
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

If port 8000 is already occupied, use:

```powershell
python -m uvicorn src.api:app --host 127.0.0.1 --port 8001
```

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API status |
| GET | `/health` | Health check |
| POST | `/predict/eta` | Predict delivery time |
| POST | `/predict/cancellation` | Predict cancellation risk |

### Interactive API Documentation

Once the API is running, open:

- Swagger UI: `http://127.0.0.1:8000/docs`
- OpenAPI schema: `http://127.0.0.1:8000/openapi.json`

Replace port `8000` with `8001` if using the alternate port.

## Testing

Run the complete test suite:

```powershell
python -m pytest tests/ -v
```

Compile source and test files:

```powershell
python -m compileall -q src tests
```

## Generated Outputs

The `data/processed/` directory contains generated analytical and evaluation outputs, including:

- Cleaned order data
- Customer segmentation results
- Anomaly detection results
- Drift reports
- Fairness evaluation reports
- RAG evaluation results
- Restaurant recommendation evaluation results

## Documentation

Detailed technical documentation is available in the `docs/` directory.

Important documents include:

- `docs/decisions.md` — Project decisions
- `docs/eda_summary.md` — Exploratory data analysis
- `docs/model_card_eta.md` — ETA model documentation
- `docs/model_card_cancel_risk.md` — Cancellation model documentation
- `docs/drift_detection.md` — Drift monitoring
- `docs/fairness_evaluation.md` — Fairness evaluation
- `docs/rag_system.md` — Customer support RAG
- `docs/customer_segmentation.md` — Customer segmentation
- `docs/restaurant_recommendation.md` — Restaurant recommendation
- `docs/anomaly_detection.md` — Anomaly detection
## Limitations

- The project uses synthetic data rather than live production data.
- Model results are dependent on the generated dataset and evaluation methodology.
- API predictions depend on the availability of the saved model artifacts.
- This project is intended for educational and demonstration purposes, not production deployment.

## Project Status

This repository represents an integrated machine learning and MLOps capstone covering data preparation, model development, evaluation, monitoring, API integration, and documentation.

For implementation details, refer to the source code and technical documentation in the repository.

## Author

Machine Learning and MLOps Capstone Project.
