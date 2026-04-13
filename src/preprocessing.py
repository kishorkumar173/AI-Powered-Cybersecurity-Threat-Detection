import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess_data(data):
    # Clean column names
    data.columns = data.columns.str.strip().str.replace(" ", "_")

    # Convert label to binary
    data['label'] = data['label'].apply(lambda x: 0 if x == 'BENIGN' else 1)

    # Drop non-numeric columns if any
    data = data.select_dtypes(include=['number'])

    # Split features and target
    X = data.drop("label", axis=1)
    y = data["label"]

    # Normalize data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y