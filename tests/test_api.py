from fastapi.testclient import TestClient
from api import create_prod_app
import pandas as pd
import json
from pathlib import Path

app = create_prod_app()
def test_health(): # server status test
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_predict(): # integration test
    client = TestClient(app)
    path = Path(__file__).resolve().parents[1] / "sample_raw_transaction.json"
    with path.open() as file: sample = json.load(file)

    response = client.post("/predict", json=sample)
    assert response.status_code == 200, response.text
    data = response.json()

    score = data["fraud_score"]
    assert type(score) in (int, float)
    assert 0 <= score <= 1
    assert type(data["flagged"]) is bool

def test_predict_missing_features(): # required features test
    client = TestClient(app)
    response = client.post("/predict", json={})
    assert response.status_code == 422, response.text

    body = response.json()
    assert body["detail"]["Missing features"]
    assert "fraud_score" not in body

def test_get_transaction():
    client = TestClient(app)
    response = client.get("/transactions/0")
    assert response.status_code == 200
    data = response.json()
    assert data["actual_class"] in (0,1)
    assert "is_fraud" not in data["features"]
    assert data["total"] > 0

def test_metrics():
    client = TestClient(app)
    response = client.get("/metrics")
    assert response.status_code == 200
    data = response.json()
    for metric in ("f1", "precision", "recall"):
        assert 0 <= data[metric] <= 1




