
import logging

from training.train_model import train_model
from evaluation.evaluate_model import evaluate_model


logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("ML-Pipeline")


def main():

    logger.info("Starting University Retention ML Pipeline")

    # Step 1: Train Random Forest model
    model, X_test, y_test = train_model()

    # Step 2: Evaluate trained model
    metrics = evaluate_model(
        model,
        X_test,
        y_test
    )

    # Step 3: Display final results
    print("\n========== ML PIPELINE COMPLETED ==========")

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")

    logger.info("ML Pipeline completed successfully.")


if __name__ == "__main__":
    main()
