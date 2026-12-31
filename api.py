from fastapi import FastAPI, HTTPException
from predict import predict_transaction
import pandas as pd
import joblib
from pathlib import Path
from fastapi.responses import FileResponse

def create_prod_app():
    model_path = Path(__file__).resolve().parent / "fraud_pipeline.joblib"
    saved = joblib.load(model_path)
    return create_app(saved["model"], saved["threshold"], saved["metrics"])

def create_app(model, threshold, metrics):
    app = FastAPI()

    @app.get("/")
    def home():
        path = Path(__file__).resolve().parent / "frontend" / "index.html"
        return FileResponse(path)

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

    @app.get("/transactions/{index}")
    def get_transaction(index: int):
        path = Path(__file__).resolve().parent / "data" / "fraud data.csv"
        dataset = pd.read_csv(path)

        if index < 0 or index >= len(dataset):
            raise HTTPException(status_code = 404, detail = "Transaction index out of range")
        row = dataset.iloc[index]

        return{
            "features": row.drop("is_fraud").to_dict(),
            "actual_class": int(row["is_fraud"]),
            "total": len(dataset)
        }
    @app.get("/metrics")
    def model_metrics():
        return metrics


    return app


