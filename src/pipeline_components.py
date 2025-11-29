# src/pipeline_components.py

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import mlflow
import dvc.api

# ------------------------------
# Step 1: Data Extraction
# ------------------------------
def get_data_from_dvc():
    """
    Fetch dataset tracked by DVC from local or remote storage.
    Returns the path to the CSV file.
    """
    path = "data/raw_data.csv"
    if not os.path.exists(path):
        # fetch from DVC remote
        dvc.api.get(path=path, repo=os.getcwd())
    print(f"Data ready at {path}")
    return path


# ------------------------------
# Step 2: Data Preprocessing
# ------------------------------
def preprocess_data(data_path, test_size=0.2, random_state=42):
    """
    Reads CSV, splits into train/test, scales features.
    Returns: X_train, X_test, y_train, y_test, scaler
    """
    df = pd.read_csv(data_path)
    X = df.drop(columns=['MedHouseVal'])  # California Housing target column
    y = df['MedHouseVal']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Preprocessing complete: data scaled and split.")
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


# ------------------------------
# Step 3: Model Training
# ------------------------------
def train_model(X_train, y_train, n_estimators=100, random_state=42, model_path="model.joblib"):
    """
    Train RandomForestRegressor and log the model in MLflow
    """
    mlflow.start_run(run_name="RandomForestTraining")

    rf = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)
    rf.fit(X_train, y_train)

    # Save the model
    joblib.dump(rf, model_path)
    mlflow.log_artifact(model_path, artifact_path="model")
    mlflow.end_run()

    print("Model training complete and logged to MLflow.")
    return model_path


# ------------------------------
# Step 4: Model Evaluation
# ------------------------------
def evaluate_model(model_path, X_test, y_test, metrics_path="metrics.txt"):
    """
    Load trained model, evaluate, save metrics, log metrics to MLflow
    """
    mlflow.start_run(run_name="RandomForestEvaluation")

    model = joblib.load(model_path)
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    with open(metrics_path, "w") as f:
        f.write(f"MSE: {mse}\nR2: {r2}\n")

    mlflow.log_metrics({"MSE": mse, "R2": r2})
    mlflow.log_artifact(metrics_path)
    mlflow.end_run()

    print(f"Evaluation complete. MSE={mse:.4f}, R2={r2:.4f}")
    return metrics_path
