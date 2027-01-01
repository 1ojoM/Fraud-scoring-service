# Fraud Scoring Service

A local machine learning application for detecting potentially fraudulent transactions. The project covers data exploration, model comparison, threshold selection, model serving, API testing, and an interactive dashboard.

## Dataset

The dataset was provided for an academic machine learning assignment and is included in the repository at `data/fraud data.csv`.

- 120,000 transactions
- 27 input features
- 11,387 fraudulent transactions (9.49%)
- Target: `is_fraud` (0 = legitimate, 1 = fraud)

The application is designed for this dataset, not as a universal fraud detection system.

## Model development

The initial notebook compares Logistic Regression, Random Forest, and two neural network configurations. Random Forest was selected for the final service.

The final pipeline includes:

- One-hot encoding for categorical features
- Numerical features passed through without scaling
- Random Forest with balanced class weights
- Stratified 80/20 train/test split
- Five-fold cross-validation
- Decision threshold selected by maximizing out-of-fold F1

### Test set performance

| Metric | Value |
| --- | ---: |
| F1 score | 0.6167 |
| Precision | 0.6993 |
| Recall | 0.5516 |

The saved training run uses a decision threshold of 0.47. Results and the selected threshold may vary between training runs.

## Application

The dashboard displays model evaluation metrics and allows users to browse dataset transactions, inspect their features, calculate a fraud score, and compare the predicted decision with the actual class.

**Flow:** Dataset → preprocessing pipeline → Random Forest → fraud score → decision → dashboard

The individual transactions shown in the dashboard can come from the full dataset. Performance metrics are computed separately on the held-out test split.

## Project structure

```text
├── data/
│   └── fraud data.csv         # Original dataset
├── Fraud prediction.ipynb    # EDA and model experiments
├── train_pipeline.ipynb       # Final model training and evaluation
├── api.py                    # FastAPI endpoints
├── predict.py                # Prediction logic
├── frontend/
│   └── index.html            # Dashboard
├── tests/
│   └── test_api.py            # Integration tests
├── Dockerfile
├── compose.yaml
├── pyproject.toml
└── uv.lock
```

## Getting started

### Requirements

- Python 3.11 and uv
- Docker Desktop with Docker Compose (optional, for containerized execution)

The dataset is included. The trained model is not committed to Git because of its size; it is generated locally.

### 1. Clone the repository and install dependencies

```bash
git clone https://github.com/1ojoM/Fraud-scoring-service.git
cd Fraud-scoring-service
uv sync --locked --python 3.11
```

### 2. Train the model

Open `train_pipeline.ipynb` in a Jupyter-compatible environment using the project's Python environment and run all cells. This generates `fraud_pipeline.joblib` and `sample_raw_transaction.json` in the project root.

### 3. Run the application

Run locally:

```bash
uv run uvicorn api:create_prod_app --factory --reload
```

Or run with Docker Compose:

```bash
docker compose up --build
```

Open http://127.0.0.1:8000/ to access the dashboard. Docker Compose mounts the included dataset read-only.

## API endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/` | Dashboard |
| GET | `/health` | Service health |
| GET | `/metrics` | Saved model evaluation metrics |
| GET | `/transactions/{index}` | Dataset transaction and actual class |
| POST | `/predict` | Fraud score and predicted flag |

## Tests

After training the model, run:

```bash
uv run python -m pytest -q
```

The five integration tests cover service health, successful predictions, missing features, transaction retrieval, and model metrics.

## Technology stack

Python, pandas, NumPy, scikit-learn, FastAPI, HTML, CSS, JavaScript, pytest, uv, Docker, and Docker Compose.

## Limitations

This project is a demonstration. The model and decision threshold are evaluated on a specific dataset and are not validated for other datasets or real world deployment. Fraud scores are not guaranteed to be calibrated probabilities.
