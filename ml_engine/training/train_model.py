
import logging
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from data.postgres_loader import load_student_data
from preprocessing.data_cleaning import clean_student_data

from config.settings import (
    FEATURE_NAMES,
    MODEL_FILE,
    RANDOM_STATE,
    N_ESTIMATORS,
    MAX_DEPTH,
    MIN_SAMPLES_SPLIT,
    TEST_SIZE,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("AzureML-Trainer")


def train_model():

    logger.info("Fetching student data from PostgreSQL...")

    df = load_student_data()

    logger.info("Cleaning student data...")

    df = clean_student_data(df)

    X = df[FEATURE_NAMES]
    y = df["is_high_risk"]

    logger.info(f"Total records: {len(df)}")
    logger.info(f"Safe students: {(y == 0).sum()}")
    logger.info(f"High Risk students: {(y == 1).sum()}")

    if y.nunique() < 2:
        raise ValueError(
            "Training requires both Safe and High Risk students."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    logger.info("Training Random Forest model...")

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_split=MIN_SAMPLES_SPLIT,
        random_state=RANDOM_STATE,
        class_weight="balanced",
    )

    model.fit(X_train, y_train)

    logger.info("Saving trained model...")

    artifact = {
        "model": model,
        "feature_names": FEATURE_NAMES,
        "total_samples": len(df),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
    }

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(artifact, MODEL_FILE)

    logger.info(f"Model saved at: {MODEL_FILE}")

    return model, X_test, y_test


if __name__ == "__main__":

    train_model()

    print("\nRandom Forest training completed!")
