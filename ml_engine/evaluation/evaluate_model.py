
import logging

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Model-Evaluation")


def evaluate_model(model, X_test, y_test):

    logger.info("Evaluating Random Forest model...")

    # Predict student risk categories
    y_pred = model.predict(X_test)

    # Calculate prediction probabilities
    y_prob = model.predict_proba(X_test)[:, 1]

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    roc_auc = roc_auc_score(y_test, y_prob)

    report = classification_report(
        y_test,
        y_pred,
        target_names=["Safe", "High Risk"],
        zero_division=0,
    )

    matrix = confusion_matrix(y_test, y_pred)

    print("\n========== MODEL EVALUATION ==========")

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")

    print("\nClassification Report:")
    print(report)

    print("\nConfusion Matrix:")
    print(matrix)

    logger.info("Model evaluation completed.")

    return {
        "accuracy": float(accuracy),
        "roc_auc": float(roc_auc),
        "confusion_matrix": matrix.tolist(),
    }
