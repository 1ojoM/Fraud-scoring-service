# Fraud scoring service

Local machine learning application for detecting potentially fraudulent transactions. The project covers data exploration, model comparison, threshold selection, model serving, API testing and an interactive dashboard. 

### Dataset
120,000 transactions 
27 input features
11,387 fraudulent transactions (9,49%)
Target: is_fraud (0 = legitimate, 1 = fraud)
The application designed for this dataset, not as a universal fraud detection system.

### Model development

Initial notebook compares Logistic Regression, Random forest, and two neural network configurations. Random forest was selected for the final service. 

Final pipeline includes:
One-hot encoding for categorical features
Numerical features passed through without scaling
random forest with balanced class weights
Stratified 80/20 train/test split 
Five-fold cross validation
Decision threshold selected by maximizing out-of-fold F1

### Test set performance
| Metric | Value |
| --- | ---: |
| F1 score | 0.6167 |
| Precision | 0.6993 |
| Recall | 0.5516 |

The saved model uses a decision threshold of 0.47. These results are from the saved training run. Results may differ with every retrain.

### Application

Dashboard displays model evaluation metrics and allows users to browse dataset transactions, view their features, calculate fraud score and compare the predicted decision with the actual class.

### **Flow** 
#### Dataset > preprocessing pipeline > Random forest > fraud score > decision > dashboard

The individual transactions shown in the dashboard can come from the full dataset. The performance metrics are computed separately on the held-out test split. 

# Project structure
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

# Getting started
Requirements
- Python 3.11 and uv
- Docker Desktop with Docker Compose (for containerized execution)
- Original dataset at data/fraud data.csv




