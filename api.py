from fastapi import FastAPI, HTTPException
from predict import predict_transaction
import pandas as pd
import joblib
from pathlib import Path

def create_prod_app():
    model_path = Path(__file__).resolve().parent / "fraud_pipeline.joblib"
    saved = joblib.load(model_path)
    return create_app(saved["model"], saved["threshold"])

def create_app(model, threshold):
    app = FastAPI()


    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/predict")
    def predict(features: dict [str,float| str]):

        expected = list(model.feature_names_in_)
        missing = sorted(set(expected) - set(features))
        extra = sorted(set(features) - set(expected))

        if missing or extra:
            raise HTTPException(status_code=422, detail={"Extra features": extra, "Missing features": missing})
        transaction = pd.DataFrame([features], columns=expected)

        score, flagged = predict_transaction(model, transaction, threshold)
        return {"fraud_score": float(score), "flagged": bool(flagged)}

    return app


