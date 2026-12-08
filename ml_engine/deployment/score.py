
import os
import json
import joblib
import pandas as pd

from pathlib import Path

FEATURE_NAMES = [
    "attendance_pct",
    "internal_marks",
    "lms_logins",
    "scholarship_encoded",
]


def init():
    """Load the registered model from Azure ML."""

    global model

    model_dir = Path(os.environ["AZUREML_MODEL_DIR"])

    model_path = model_dir / "risk_model.pkl"

    artifact = joblib.load(model_path)

    model = artifact["model"]

    print("Azure ML model loaded successfully.")


def run(raw_data):
    """Predict student academic risk."""

    try:
        if isinstance(raw_data, str):
            data = json.loads(raw_data)
        else:
            data = raw_data

        if isinstance(data, dict) and "data" in data:
            data = data["data"]

        input_df = pd.DataFrame(data)

        missing_features = [
            feature for feature in FEATURE_NAMES
            if feature not in input_df.columns
        ]

        if missing_features:
            raise ValueError(
                f"Missing features: {missing_features}"
            )

        input_df = input_df[FEATURE_NAMES]

        predictions = model.predict(input_df)

        probabilities = model.predict_proba(input_df)

        high_risk_index = list(model.classes_).index(1)

        high_risk_probabilities = probabilities[
            :, high_risk_index
        ]

        results = []

        for prediction, probability in zip(
            predictions, high_risk_probabilities
        ):

            results.append({
                "risk_category": (
                    "High Risk" if prediction == 1 else "Safe"
                ),
                "high_risk_probability": round(
                    float(probability), 4
                ),
            })

        return results

    except Exception as error:
        return {"error": str(error)}




