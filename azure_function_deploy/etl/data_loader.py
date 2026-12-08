
"""
ETL Pipeline: Academic Data Cleaner and Replacement Loader

Extract:
    Reads student data from CSV files or Azure Blob streams.

Transform:
    Validates columns, cleans missing values,
    converts data types, and normalizes values.

Load:
    Replaces the existing dataset in PostgreSQL
    with the latest valid CSV data.

IMPORTANT:
    This is a FULL REPLACEMENT loader.
    It deletes existing records from:
        intervention_logs
        risk_predictions
        academic_logs
        students

    Then inserts the latest CSV records.

    All database changes happen in one transaction.
"""

import sys
import io
import logging
from pathlib import Path
from typing import Union

import pandas as pd
from sqlalchemy.orm import Session

# --------------------------------------------------
# 1. Project Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.database import SessionLocal, init_db
from app.models import Student, AcademicLog, utc_now


# --------------------------------------------------
# 2. Logging Configuration
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)

logger = logging.getLogger("DataLoader")


# --------------------------------------------------
# 3. Required CSV Columns
# --------------------------------------------------

REQUIRED_COLUMNS = [
    "student_id",
    "name",
    "department",
    "enrollment_year",
    "scholarship_status",
    "attendance_pct",
    "internal_marks",
    "lms_logins",
]


# --------------------------------------------------
# 4. Data Cleaning Function
# --------------------------------------------------

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:

    logger.info("Starting dataframe cleaning.")

    df = df.copy()

    original_count = len(df)

    logger.info("Original extracted records: %s", original_count)

    # Normalize column names
    df.columns = [
        str(col).strip().lower()
        for col in df.columns
    ]

    # Validate required columns
    missing_cols = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Missing mandatory columns: {', '.join(missing_cols)}"
        )

    # Clean string columns
    for col in ["student_id", "name", "department"]:
        df[col] = (
            df[col]
            .fillna("")
            .astype(str)
            .str.strip()
        )

    # Missing student IDs
    missing_id = (
        (df["student_id"] == "") |
        (df["student_id"].str.lower() == "nan")
    )

    # Missing student names
    missing_name = (
        (df["name"] == "") |
        (df["name"].str.lower() == "nan")
    )

    missing_id_count = int(missing_id.sum())
    missing_name_count = int(missing_name.sum())

    logger.info("Missing student IDs: %s", missing_id_count)
    logger.info("Missing student names: %s", missing_name_count)

    # Remove invalid identities
    invalid_identity = missing_id | missing_name

    removed_identity_count = int(invalid_identity.sum())

    df = df[~invalid_identity].copy()

    # Validate enrollment year
    df["enrollment_year"] = pd.to_numeric(
        df["enrollment_year"],
        errors="coerce"
    )

    invalid_year = (
        df["enrollment_year"].isna() |
        (df["enrollment_year"] < 1900) |
        (df["enrollment_year"] > 2100) |
        (df["enrollment_year"] % 1 != 0)
    )

    invalid_year_count = int(invalid_year.sum())

    df = df[~invalid_year].copy()

    df["enrollment_year"] = (
        df["enrollment_year"].astype(int)
    )

    # Clean attendance percentage
    df["attendance_pct"] = pd.to_numeric(
        df["attendance_pct"],
        errors="coerce"
    ).fillna(0.0).clip(0.0, 100.0)

    # Clean internal marks
    df["internal_marks"] = pd.to_numeric(
        df["internal_marks"],
        errors="coerce"
    ).fillna(0.0).clip(0.0, 100.0)

    # Clean LMS logins
    df["lms_logins"] = pd.to_numeric(
        df["lms_logins"],
        errors="coerce"
    ).fillna(0).clip(lower=0)

    df["lms_logins"] = df["lms_logins"].astype(int)

    # Normalize scholarship status
    scholarship_values = (
        df["scholarship_status"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    yes_values = ["yes", "y", "true", "1"]

    df["scholarship_status"] = scholarship_values.apply(
        lambda value: "Yes" if value in yes_values else "No"
    )

    # Remove duplicate student IDs
    duplicate_count = int(
        df.duplicated(
            subset=["student_id"],
            keep="last"
        ).sum()
    )

    if duplicate_count:
        logger.warning(
            "Duplicate student IDs found: %s. Keeping last occurrence.",
            duplicate_count
        )

    df = df.drop_duplicates(
        subset=["student_id"],
        keep="last"
    ).copy()

    valid_count = len(df)

    rejected_count = original_count - valid_count

    logger.info("------------------------------------------")
    logger.info("ETL DATA CLEANING SUMMARY")
    logger.info("------------------------------------------")
    logger.info("Extracted records        : %s", original_count)
    logger.info("Missing student IDs      : %s", missing_id_count)
    logger.info("Missing student names    : %s", missing_name_count)
    logger.info("Removed invalid identity : %s", removed_identity_count)
    logger.info("Invalid enrollment years : %s", invalid_year_count)
    logger.info("Duplicate student IDs    : %s", duplicate_count)
    logger.info("Valid records            : %s", valid_count)
    logger.info("Rejected/removed records : %s", rejected_count)
    logger.info("------------------------------------------")

    return df.reset_index(drop=True)


# --------------------------------------------------
# 5. Extract Function
# --------------------------------------------------

def extract_csv_data(
    file_source: Union[str, Path, io.BytesIO, io.StringIO]
) -> pd.DataFrame:

    logger.info("Starting CSV extraction.")

    if isinstance(file_source, (str, Path)):

        file_path = Path(file_source)

        if not file_path.exists():
            raise FileNotFoundError(
                f"CSV file not found: {file_path}"
            )

        raw_df = pd.read_csv(file_path)

    else:
        raw_df = pd.read_csv(file_source)

    logger.info("------------------------------------------")
    logger.info("CSV EXTRACTION SUMMARY")
    logger.info("------------------------------------------")
    logger.info("CSV records: %s", len(raw_df))
    logger.info("CSV columns: %s", list(raw_df.columns))
    logger.info("------------------------------------------")

    return raw_df


# --------------------------------------------------
# 6. Get Database Tables for Replacement
# --------------------------------------------------

def get_replacement_tables():

    """
    Get actual SQLAlchemy table objects.

    This avoids depending on the names of ORM model classes
    for risk_predictions and intervention_logs.
    """

    metadata = Student.__table__.metadata

    tables_by_name = {
        table.name: table
        for table in metadata.tables.values()
    }

    required_tables = [
        "intervention_logs",
        "risk_predictions",
        "academic_logs",
        "students",
    ]

    missing_tables = [
        name for name in required_tables
        if name not in tables_by_name
    ]

    if missing_tables:
        raise RuntimeError(
            "Required database tables not found in SQLAlchemy metadata: "
            + ", ".join(missing_tables)
        )

    return [
        tables_by_name[name]
        for name in required_tables
    ]


# --------------------------------------------------
# 7. Load Function - FULL REPLACEMENT
# --------------------------------------------------

def load_csv_data(
    file_source: Union[str, Path, io.BytesIO, io.StringIO],
    db: Session
) -> dict:

    """
    Replace the complete existing dataset with the latest CSV.

    Process:

    1. Extract CSV.
    2. Clean and validate data.
    3. Reject empty datasets.
    4. Delete dependent records first.
    5. Delete existing students.
    6. Insert latest students.
    7. Insert latest academic logs.
    8. Commit everything together.

    If any database operation fails, rollback everything.
    """

    # --------------------------------------------------
    # EXTRACT
    # --------------------------------------------------

    raw_df = extract_csv_data(file_source)

    # Prevent accidental replacement with an empty file
    if raw_df.empty:
        raise ValueError(
            "CSV contains no records. Existing database data was not changed."
        )

    # --------------------------------------------------
    # TRANSFORM
    # --------------------------------------------------

    cleaned_df = clean_dataframe(raw_df)

    # Safety check before any deletion
    if cleaned_df.empty:
        raise ValueError(
            "CSV contains no valid student records. "
            "Existing database data was not changed."
        )

    students_created = 0
    logs_created = 0

    try:

        # --------------------------------------------------
        # LOAD - DELETE OLD DATA
        # --------------------------------------------------

        logger.info("Starting FULL DATA REPLACEMENT.")

        replacement_tables = get_replacement_tables()

        for table in replacement_tables:

            result = db.execute(
                table.delete()
            )

            logger.info(
                "Deleted %s old records from %s",
                result.rowcount,
                table.name
            )

        # --------------------------------------------------
        # INSERT LATEST STUDENTS
        # --------------------------------------------------

        student_objects = []

        for _, row in cleaned_df.iterrows():

            student = Student(
                student_id=str(row["student_id"]),
                name=str(row["name"]),
                department=str(row["department"]),
                enrollment_year=int(row["enrollment_year"]),
                scholarship_status=str(
                    row["scholarship_status"]
                )
            )

            student_objects.append(student)

        db.add_all(student_objects)

        students_created = len(student_objects)

        # Ensure students exist before academic logs are inserted
        db.flush()

        logger.info(
            "Inserted latest student records: %s",
            students_created
        )

        # --------------------------------------------------
        # INSERT LATEST ACADEMIC LOGS
        # --------------------------------------------------

        academic_log_objects = []

        for _, row in cleaned_df.iterrows():

            log_entry = AcademicLog(
                student_id=str(row["student_id"]),
                attendance_pct=float(row["attendance_pct"]),
                internal_marks=float(row["internal_marks"]),
                lms_logins=int(row["lms_logins"]),
                recorded_date=utc_now()
            )

            academic_log_objects.append(log_entry)

        db.add_all(academic_log_objects)

        logs_created = len(academic_log_objects)

        # --------------------------------------------------
        # COMMIT TRANSACTION
        # --------------------------------------------------

        db.commit()

        logger.info("------------------------------------------")
        logger.info("FULL DATA REPLACEMENT SUCCESSFUL")
        logger.info("------------------------------------------")
        logger.info("Previous dataset removed.")
        logger.info("Latest CSV records       : %s", len(cleaned_df))
        logger.info("Students inserted        : %s", students_created)
        logger.info("Academic logs inserted   : %s", logs_created)
        logger.info("Old risk predictions     : Removed")
        logger.info("Old intervention logs    : Removed")
        logger.info("------------------------------------------")

        return {
            "status": "success",
            "operation": "full_replacement",
            "total_records": len(cleaned_df),
            "students_created": students_created,
            "academic_logs_created": logs_created
        }

    except Exception:

        db.rollback()

        logger.exception(
            "Full data replacement failed. "
            "Database transaction rolled back."
        )

        raise


# --------------------------------------------------
# 8. Standalone CLI Runner
# --------------------------------------------------

def run_standalone_loader(csv_file: str = None):

    init_db()

    if not csv_file:

        csv_file = ROOT_DIR / "etl" / "sample_students.csv"

        if not Path(csv_file).exists():

            print(
                f"Sample data not found. Generating at {csv_file}..."
            )

            from etl.generate_sample_data import (
                generate_sample_dataset
            )

            generate_sample_dataset(
                output_path=csv_file
            )

    db = SessionLocal()

    try:

        print(f"\nStarting FULL DATA REPLACEMENT from: {csv_file}")

        result = load_csv_data(
            csv_file,
            db
        )

        print("\nData Replacement Complete!")

        print(
            f"  - Total records: {result['total_records']}"
        )

        print(
            f"  - Students inserted: {result['students_created']}"
        )

        print(
            f"  - Academic logs inserted: "
            f"{result['academic_logs_created']}"
        )

    finally:
        db.close()


# --------------------------------------------------
# 9. Main Entry Point
# --------------------------------------------------

if __name__ == "__main__":

    target = (
        sys.argv[1]
        if len(sys.argv) > 1
        else None
    )

    run_standalone_loader(target)
