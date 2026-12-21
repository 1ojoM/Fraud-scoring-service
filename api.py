from fastapi import FastAPI, HTTPException
from predict import predict_transaction
import pandas as pd
import joblib
from pathlib import Path
app = FastAPI()
model_path = Path(__file__).resolve().parent / "fraud_model.joblib"
saved = joblib.load(model_path)
@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(features: dict [str,float]):

    expected = list(saved["model"].feature_names_in_)
    missing = sorted(set(expected) - set(features))
    extra = sorted(set(features) - set(expected))

    if missing or extra:
        raise HTTPException(status_code=422, detail={"Extra features": extra, "Missing features": missing})
    transaction = pd.DataFrame([features], columns=expected)

    score, flagged = predict_transaction(saved["model"], transaction, saved["threshold"])
    return {"fraud_score": float(score), "flagged": bool(flagged)}


