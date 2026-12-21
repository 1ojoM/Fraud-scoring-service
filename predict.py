import joblib
import pandas as pd

def predict_transaction(model, transaction, threshold):
    probs = model.predict_proba(transaction)
    score = probs[0, 1]
    if score >= threshold:
        flagged = True
    else:
        flagged = False

    return score, flagged

if __name__ == "__main__":

    artifact = joblib.load("fraud_model.joblib")
    transaction = pd.read_csv("sample_transaction.csv")

    model = artifact["model"]

    threshold = artifact["threshold"]

    print(predict_transaction(model, transaction, threshold))