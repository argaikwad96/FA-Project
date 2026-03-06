from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("../models/fraud_model.pkl")


@app.route("/")
def home():
    return "Financial Fraud Detection API Running"


@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    df = pd.DataFrame([data])

    prediction = model.predict(df)

    result = "Fraud" if prediction[0] == 1 else "Legitimate"

    return jsonify({"prediction": result})


if __name__ == "__main__":
    app.run(debug=True)