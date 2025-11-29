# src/model_training.py

from pipeline_components import get_data_from_dvc, preprocess_data, train_model, evaluate_model

def main():
    # Step 1: Get data
    data_path = get_data_from_dvc()

    # Step 2: Preprocess
    X_train, X_test, y_train, y_test, scaler = preprocess_data(data_path)

    # Step 3: Train model
    model_path = train_model(X_train, y_train)

    # Step 4: Evaluate model
    metrics_path = evaluate_model(model_path, X_test, y_test)

if __name__ == "__main__":
    main()
