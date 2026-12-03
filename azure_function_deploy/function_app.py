import os
import io
import math
import logging
from datetime import datetime, timezone

import azure.functions as func
import requests

from app.database import SessionLocal, init_db
from app.models import Student, RiskPrediction
from etl.data_loader import load_csv_data


logger = logging.getLogger(__name__)

app = func.FunctionApp()

BATCH_SIZE = 100


def determine_top_risk_factor(
    attendance: float,
    marks: float,
    logins: int,
    risk_score: float
) -> str:

    attendance_flag = attendance < 70.0
    marks_flag = marks < 45.0
    logins_flag = logins < 15

    if attendance_flag and marks_flag:
        return (
            f"Severe Compound Risk: Low Attendance "
            f"({attendance:.0f}%) & Marks ({marks:.0f}/100)"
        )

    elif attendance_flag:
        return (
            f"Low Attendance "
            f"({attendance:.0f}%, Below 70% Policy)"
        )

    elif marks_flag:
        return (
            f"Low Internal Marks "
            f"({marks:.0f}/100, Below 45 passing threshold)"
        )

    elif logins_flag:
        return f"Low LMS Engagement ({logins} portal logins)"

    elif risk_score >= 0.40:

        if attendance < 75.0:
            return f"Borderline Attendance ({attendance:.0f}%)"

        elif marks < 55.0:
            return f"Marginal Internal Marks ({marks:.0f}/100)"

        else:
            return f"Low LMS Activity ({logins} logins)"

    else:
        return "Stable Academic Performance (Good Standing)"


def get_azure_ml_predictions(records: list) -> list:

    endpoint_url = os.getenv("AML_ENDPOINT_URL")
    endpoint_key = os.getenv("AML_ENDPOINT_KEY")

    if not endpoint_url:
        raise ValueError("AML_ENDPOINT_URL is missing.")

    if not endpoint_key:
        raise ValueError("AML_ENDPOINT_KEY is missing.")

    if endpoint_key.startswith("@Microsoft.KeyVault("):
        raise ValueError("Azure ML endpoint Key Vault reference is unresolved.")

    headers = {
        "Authorization": f"Bearer {endpoint_key}",
        "Content-Type": "application/json"
    }

    all_predictions = []

    for start in range(0, len(records), BATCH_SIZE):

        batch = records[start:start + BATCH_SIZE]

        payload = {
            "data": [
                {
                    "attendance_pct": row["attendance_pct"],
                    "internal_marks": row["internal_marks"],
                    "lms_logins": row["lms_logins"],
                    "scholarship_encoded": row["scholarship_encoded"]
                }
                for row in batch
            ]
        }

        response = requests.post(
            endpoint_url,
            headers=headers,
            json=payload,
            timeout=(10, 120)
        )

        response.raise_for_status()

        predictions = response.json()

        if isinstance(predictions, dict) and "error" in predictions:
            raise RuntimeError(
                f"Azure ML prediction error: {predictions['error']}"
            )

        if not isinstance(predictions, list):
            raise ValueError("Azure ML response is not a prediction list.")

        if len(predictions) != len(batch):
            raise ValueError(
                "Azure ML response count does not match input count."
            )

        for prediction in predictions:

            if not isinstance(prediction, dict):
                raise ValueError("Invalid prediction record from Azure ML.")

            if "high_risk_probability" not in prediction:
                raise ValueError(
                    "Azure ML response is missing high_risk_probability."
                )

            probability = float(prediction["high_risk_probability"])

            if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                raise ValueError("Invalid risk probability returned by Azure ML.")

            all_predictions.append(probability)

    return all_predictions


def save_student_predictions(db, records: list) -> dict:

    if not records:
        raise ValueError("No student records available for prediction.")

    probabilities = get_azure_ml_predictions(records)

    if len(probabilities) != len(records):
        raise ValueError("Prediction count does not match student count.")

    prediction_objects = []

    high_count = 0
    medium_count = 0
    low_count = 0

    now = datetime.now(timezone.utc)

    for record, probability in zip(records, probabilities):

        attendance = record["attendance_pct"]
        marks = record["internal_marks"]
        logins = record["lms_logins"]

        risk_score = probability

        # Preserve existing application classification rules.
        if (
            risk_score > 0.70
            or attendance < 70.0
            or marks < 45.0
        ):
            risk_level = "High"
            high_count += 1

            if risk_score < 0.70:
                risk_score = max(risk_score, 0.75)

        elif risk_score >= 0.40:
            risk_level = "Medium"
            medium_count += 1

        else:
            risk_level = "Low"
            low_count += 1

        top_factor = determine_top_risk_factor(
            attendance,
            marks,
            logins,
            risk_score
        )

        prediction_objects.append(
            RiskPrediction(
                student_id=record["student_id"],
                risk_score=round(risk_score, 3),
                risk_level=risk_level,
                top_risk_factor=top_factor,
                predicted_at=now
            )
        )

    # Save the complete batch in one transaction.
    db.add_all(prediction_objects)
    db.commit()

    result = {
        "status": "success",
        "total_processed": len(records),
        "high_risk": high_count,
        "medium_risk": medium_count,
        "low_risk": low_count
    }

    logger.info("Azure ML prediction batch saved: %s", result)

    return result


@app.blob_trigger(
    arg_name="myblob",
    path="student-uploads/{name}",
    connection="AzureWebJobsStorage"
)
def university_blob_trigger(myblob: func.InputStream):

    logger.info("University ETL function started")
    logger.info("Blob name: %s", myblob.name)
    logger.info("Blob size: %s bytes", myblob.length)

    db = None

    try:

        # Step 1: Process only CSV files.
        if not myblob.name.lower().endswith(".csv"):
            logger.warning("Skipping non-CSV file: %s", myblob.name)
            return

        # Step 2: Read uploaded CSV content.
        content = myblob.read()
        logger.info("File received: %s bytes", len(content))

        # Step 3: Initialize PostgreSQL.
        init_db()

        # Step 4: Create database session.
        db = SessionLocal()

        # Step 5: Run existing ETL.
        csv_file = io.BytesIO(content)

        etl_result = load_csv_data(csv_file, db)

        logger.info("ETL result: %s", etl_result)

        if not isinstance(etl_result, dict):
            raise RuntimeError("ETL returned an invalid result.")

        if etl_result.get("status") != "success":
            raise RuntimeError("ETL did not complete successfully.")

        logger.info("ETL committed successfully.")

        # Step 6: Fetch students and their latest academic logs.
        students = (
            db.query(Student)
            .order_by(Student.student_id)
            .all()
        )

        records = []

        for student in students:

            academic_log = student.latest_academic_log

            if academic_log is None:
                raise ValueError(
                    f"Academic log missing for {student.student_id}"
                )

            records.append({
                "student_id": student.student_id,
                "attendance_pct": float(academic_log.attendance_pct),
                "internal_marks": float(academic_log.internal_marks),
                "lms_logins": int(academic_log.lms_logins),
                "scholarship_encoded": (
                    1 if student.scholarship_status.strip().lower() == "yes"
                    else 0
                )
            })

        if not records:
            raise ValueError("No students available after ETL.")

        logger.info(
            "Students ready for Azure ML inference: %s",
            len(records)
        )

        # Step 7: Call Azure ML and save predictions.
        prediction_result = save_student_predictions(db, records)

        logger.info("Azure ML predictions completed: %s", prediction_result)

        logger.info("University ETL and ML processing completed successfully.")

    except Exception:

        if db is not None:
            db.rollback()

        logger.exception("University ETL or ML processing failed.")
        raise

    finally:

        if db is not None:
            db.close()

# --------------------------------------------------
# 8. Automatic Azure ML inference job submission
# --------------------------------------------------

@app.timer_trigger(
    schedule="0 */1 * * * *",
    arg_name="timer",
    run_on_startup=False,
    use_monitor=True
)
def submit_pending_student_inference_job(
    timer: func.TimerRequest
):

    logger.info("Automatic inference job monitor started.")

    from pathlib import Path
    from azure.identity import DefaultAzureCredential
    from azure.ai.ml import MLClient, load_job
    from sqlalchemy import text
    from app.database import engine

    lock_key = 846201203

    try:

        # Step 1: Read Azure ML workspace settings.
        subscription_id = os.getenv("AZURE_SUBSCRIPTION_ID")
        resource_group = os.getenv("AZURE_ML_RESOURCE_GROUP")
        workspace_name = os.getenv("AZURE_ML_WORKSPACE_NAME")

        if not all([
            subscription_id,
            resource_group,
            workspace_name
        ]):
            raise ValueError("Azure ML workspace settings are missing.")

        # Step 2: Acquire PostgreSQL advisory lock.
        with engine.connect() as lock_connection:

            lock_acquired = lock_connection.execute(
                text("SELECT pg_try_advisory_lock(:lock_key)"),
                {"lock_key": lock_key}
            ).scalar()

            lock_connection.commit()

            if not lock_acquired:
                logger.info(
                    "Another timer execution holds the lock. "
                    "Skipping this execution."
                )
                return

            try:

                logger.info("PostgreSQL advisory lock acquired.")

                # Step 3: Check pending student events.
                pending = lock_connection.execute(
                    text("""
                        SELECT EXISTS (
                            SELECT 1
                            FROM public.student_insert_events
                            WHERE status = 'PENDING'
                        )
                    """)
                ).scalar()

                lock_connection.commit()

                if not pending:
                    logger.info(
                        "No pending student events. Nothing to submit."
                    )
                    return

                logger.info("Pending student events detected.")

                # Step 4: Authenticate using managed identity.
                credential = DefaultAzureCredential()

                ml_client = MLClient(
                    credential=credential,
                    subscription_id=subscription_id,
                    resource_group_name=resource_group,
                    workspace_name=workspace_name
                )

                # Step 5: Prevent duplicate active inference jobs.
                active_statuses = {
                    "notstarted",
                    "starting",
                    "provisioning",
                    "preparing",
                    "queued",
                    "running",
                    "finalizing",
                    "canceling",
                    "cancelrequested"
                }

                for existing_job in ml_client.jobs.list():

                    status = str(
                        getattr(
                            existing_job.status,
                            "value",
                            existing_job.status
                        )
                    ).lower()

                    if (
                        getattr(existing_job, "display_name", None)
                        == "university-retention-inference"
                        and status in active_statuses
                    ):

                        logger.info(
                            "Inference job already active: %s",
                            existing_job.name
                        )
                        return

                # Step 6: Load the existing inference YAML.
                project_dir = Path(__file__).resolve().parent

                yaml_path = (
                    project_dir
                    / "ml_engine_job"
                    / "inference"
                    / "inference_job.yml"
                )

                if not yaml_path.exists():
                    raise FileNotFoundError(
                        f"Inference YAML not found: {yaml_path}"
                    )

                inference_job = load_job(
                    source=str(yaml_path)
                )

                # Step 7: Submit Azure ML inference job.
                submitted_job = ml_client.jobs.create_or_update(
                    inference_job
                )

                logger.info(
                    "Automatic Azure ML inference job submitted. "
                    "Job name: %s, status: %s",
                    submitted_job.name,
                    submitted_job.status
                )

            finally:

                # Step 8: Always release the PostgreSQL lock.
                lock_connection.execute(
                    text("SELECT pg_advisory_unlock(:lock_key)"),
                    {"lock_key": lock_key}
                ).scalar()

                lock_connection.commit()

                logger.info("PostgreSQL advisory lock released.")

    except Exception:

        logger.exception(
            "Automatic Azure ML job submission failed."
        )
        raise