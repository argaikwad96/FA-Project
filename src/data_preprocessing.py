import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(path):
    # Load dataset
    data = pd.read_csv(path)
    return data


def preprocess_data(data):

    # Separate features and target
    X = data.drop("isFraud", axis=1)
    y = data["isFraud"]

    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    return X_train, X_test, y_train, y_test