
from pathlib import Path

# ML Engine directory
ML_DIR = Path(__file__).resolve().parent.parent

# Project root directory
PROJECT_ROOT = ML_DIR.parent

# Model storage directory
MODEL_DIR = ML_DIR / "artifacts"

# Trained model path
MODEL_FILE = MODEL_DIR / "risk_model.pkl"

# Input features
FEATURE_NAMES = [
    "attendance_pct",
    "internal_marks",
    "lms_logins",
    "scholarship_encoded",
]

# Risk classification thresholds
ATTENDANCE_THRESHOLD = 70.0
MARKS_THRESHOLD = 45.0

# Random Forest configuration
RANDOM_STATE = 42
N_ESTIMATORS = 100
MAX_DEPTH = 5
MIN_SAMPLES_SPLIT = 4
TEST_SIZE = 0.25
