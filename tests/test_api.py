from fastapi.testclient import TestClient
from api import create_prod_app
import pandas as pd

app = create_prod_app()
def test_health():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_predict():
    client = TestClient(app)
    set = pd.read_csv("sample_transaction.csv")
    sample = set.iloc[0].to_dict()

    response = client.post("/predict", json=sample)
    assert response.status_code == 200, response.text
    data = response.json()

    score = data["fraud_score"]
    assert type(score) in (int, float)
    assert 0 <= score <= 1
    assert type(data["flagged"]) is bool

def test_predict_missing_features():
    client = TestClient(app)
    response = client.post("/predict", json={})
    assert response.status_code == 422, response.text

    body = response.json()
    assert body["detail"]["Missing features"]
    assert "fraud_score" not in body



