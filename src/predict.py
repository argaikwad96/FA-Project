import joblib
import pandas as pd

model = joblib.load("../models/fraud_model.pkl")

def predict_fraud():

    data = pd.DataFrame({
        "transaction_id":[2],
        "amount":[50000],
        "oldbalanceOrg":[60000],
        "newbalanceOrig":[10000],
        "oldbalanceDest":[0],
        "newbalanceDest":[50000]
    })

    prediction = model.predict(data)

    if prediction[0] == 1:
        print("⚠ Fraud Transaction")
    else:
        print("✅ Legitimate Transaction")

predict_fraud()