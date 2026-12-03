
import pandas as pd

from config.settings import (
    FEATURE_NAMES,
    ATTENDANCE_THRESHOLD,
    MARKS_THRESHOLD,
)


def clean_student_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and prepare student data for model training."""

    if df.empty:
        raise ValueError("Student dataset is empty.")

    required_columns = [
        "student_id",
        "scholarship_status",
        "attendance_pct",
        "internal_marks",
        "lms_logins",
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df.copy()

    # Keep one record per student
    df = df.drop_duplicates(
        subset=["student_id"],
        keep="first"
    )

    # Convert numeric columns
    numeric_columns = [
        "attendance_pct",
        "internal_marks",
        "lms_logins",
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove records with missing required values
    df = df.dropna(
        subset=numeric_columns + ["scholarship_status"]
    )

    # Validate numeric ranges
    df = df[
        df["attendance_pct"].between(0, 100)
        & df["internal_marks"].between(0, 100)
        & (df["lms_logins"] >= 0)
    ].copy()

    # Encode scholarship status
    scholarship = (
        df["scholarship_status"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    invalid_status = ~scholarship.isin(["yes", "no"])

    if invalid_status.any():
        raise ValueError(
            "Unexpected scholarship status values found."
        )

    df["scholarship_encoded"] = scholarship.map(
        {"yes": 1, "no": 0}
    )

    # Generate target label using existing business rules
    df["is_high_risk"] = (
        (df["attendance_pct"] < ATTENDANCE_THRESHOLD)
        | (df["internal_marks"] < MARKS_THRESHOLD)
    ).astype(int)

    # Ensure required model features exist
    df = df.dropna(subset=FEATURE_NAMES)

    if df.empty:
        raise ValueError("No valid student records remain.")

    return df
