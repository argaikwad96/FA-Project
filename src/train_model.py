import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from data_preprocessing import load_data, preprocess_data

data = load_data("../data/transactions.csv")

X_train, X_test, y_train, y_test = preprocess_data(data)

model = RandomForestClassifier(n_estimators=100)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)

joblib.dump(model, "../models/fraud_model.pkl")

print("Model saved!")