# --------------------------------------------------
# 1. Imports and logging
# --------------------------------------------------

import os
import logging
import requests
import psycopg

from azure.identity import DefaultAzureCredential
from azure.keyvault.secrets import SecretClient


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

logger = logging.getLogger("university_retention_inference")


# --------------------------------------------------
# 2. Retrieve secrets from Azure Key Vault
# --------------------------------------------------

def get_secret(secret_name):

    vault_url = os.environ.get("KEY_VAULT_URL")

    if not vault_url:
        raise ValueError("KEY_VAULT_URL is missing.")

    credential = DefaultAzureCredential()

    client = SecretClient(
        vault_url=vault_url,
        credential=credential
    )

    secret = client.get_secret(secret_name)

    return secret.value


# --------------------------------------------------
# 3. PostgreSQL database connection
# --------------------------------------------------



def get_database_connection():

    secret_name = os.environ.get(
        "POSTGRES_SECRET_NAME",
        "database-url"
    )

    database_url = get_secret(secret_name).strip()

    # Convert SQLAlchemy URL to psycopg-compatible URL
    if database_url.startswith("postgresql+psycopg2://"):
        database_url = database_url.replace(
            "postgresql+psycopg2://",
            "postgresql://",
            1
        )

    if not database_url.startswith(
        ("postgres://", "postgresql://")
    ):
        raise ValueError(
            "Unsupported PostgreSQL connection string format."
        )

    # sslmode=require is already present in your URL
    db = psycopg.connect(database_url)

    logger.info("PostgreSQL connection established.")

    return db



# --------------------------------------------------
# 4. Fetch pending student events
# --------------------------------------------------

def get_pending_events(db):

    query = """
        WITH selected_students AS (
            SELECT DISTINCT student_id
            FROM student_insert_events
            WHERE status = 'PENDING'
            ORDER BY student_id
            LIMIT 100
        )
        SELECT
            e.id,
            e.student_id
        FROM student_insert_events AS e
        INNER JOIN selected_students AS s
            ON e.student_id = s.student_id
        WHERE e.status = 'PENDING'
        ORDER BY e.id
        FOR UPDATE OF e SKIP LOCKED
    """

    with db.cursor() as cursor:

        cursor.execute(query)

        events = cursor.fetchall()

    logger.info(
        "Pending events fetched: %s",
        len(events)
    )

    return events


# --------------------------------------------------
# 5. Retrieve latest student features
# --------------------------------------------------

def get_student_features(db, student_ids):

    if not student_ids:
        return []

    query = """
        SELECT DISTINCT ON (s.student_id)
            s.student_id,
            s.scholarship_status,
            al.attendance_pct,
            al.internal_marks,
            al.lms_logins
        FROM public.students AS s
        INNER JOIN public.academic_logs AS al
            ON s.student_id = al.student_id
        WHERE s.student_id = ANY(%s)
        ORDER BY
            s.student_id,
            al.recorded_date DESC
    """

    records = []

    with db.cursor() as cursor:

        cursor.execute(query, (student_ids,))
        rows = cursor.fetchall()

    for row in rows:

        student_id = row[0]
        scholarship_status = str(row[1]).strip().lower()

        if scholarship_status not in ("yes", "no"):
            logger.warning(
                "Skipping student %s: invalid scholarship status.",
                student_id
            )
            continue

        try:
            attendance = float(row[2])
            marks = float(row[3])
            logins = int(row[4])

        except (TypeError, ValueError):
            logger.warning(
                "Skipping student %s: invalid academic features.",
                student_id
            )
            continue

        if not (
            0 <= attendance <= 100
            and 0 <= marks <= 100
            and logins >= 0
        ):
            logger.warning(
                "Skipping student %s: academic values outside valid ranges.",
                student_id
            )
            continue

        records.append({
            "student_id": student_id,
            "attendance_pct": attendance,
            "internal_marks": marks,
            "lms_logins": logins,
            "scholarship_encoded": (
                1 if scholarship_status == "yes" else 0
            )
        })

    logger.info(
        "Valid student feature records retrieved: %s",
        len(records)
    )

    return records


# --------------------------------------------------
# 6. Call existing Azure ML online endpoint
# --------------------------------------------------

def call_azure_ml(records):

    if not records:
        return []

    endpoint_url = os.environ.get("AML_ENDPOINT_URL")

    if not endpoint_url:
        raise ValueError("AML_ENDPOINT_URL is missing.")

    key_secret_name = os.environ.get(
        "AML_KEY_SECRET_NAME",
        "aml-endpoint-key"
    )

    endpoint_key = get_secret(key_secret_name)

    # Send only the four features expected by score.py.
    payload = [
        {
            "attendance_pct": record["attendance_pct"],
            "internal_marks": record["internal_marks"],
            "lms_logins": record["lms_logins"],
            "scholarship_encoded": record["scholarship_encoded"]
        }
        for record in records
    ]

    response = requests.post(
        endpoint_url,
        headers={
            "Authorization": f"Bearer {endpoint_key}",
            "Content-Type": "application/json"
        },
        json={"data": payload},
        timeout=120
    )

    response.raise_for_status()

    predictions = response.json()

    if isinstance(predictions, dict) and "error" in predictions:
        raise RuntimeError(
            f"Azure ML endpoint error: {predictions['error']}"
        )

    if not isinstance(predictions, list):
        raise ValueError(
            "Azure ML endpoint returned an unexpected response format."
        )

    if len(predictions) != len(records):
        raise ValueError(
            "Prediction count does not match student record count."
        )

    for prediction in predictions:

        if "high_risk_probability" not in prediction:
            raise ValueError(
                "Azure ML response is missing high_risk_probability."
            )

        probability = float(
            prediction["high_risk_probability"]
        )

        if not 0 <= probability <= 1:
            raise ValueError(
                "Azure ML returned an invalid risk probability."
            )

    logger.info(
        "Azure ML inference successful for %s students.",
        len(predictions)
    )

    return predictions


# --------------------------------------------------
# 7. Determine the student's primary risk factor
# --------------------------------------------------

def determine_top_risk_factor(
    attendance,
    marks,
    logins,
    risk_score
):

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
            f"Low Attendance ({attendance:.0f}%, Below 70% Policy)"
        )

    elif marks_flag:
        return (
            f"Low Internal Marks ({marks:.0f}/100, "
            f"Below 45 passing threshold)"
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


# --------------------------------------------------
# 7. Save one prediction per unique student
# --------------------------------------------------

def save_predictions(db, events, records, predictions):

    prediction_map = {
        record["student_id"]: prediction
        for record, prediction in zip(records, predictions)
    }

    record_map = {
        record["student_id"]: record
        for record in records
    }

    event_ids_by_student = {}

    for event_id, student_id in events:
        event_ids_by_student.setdefault(
            student_id, []
        ).append(event_id)

    processed_students = 0
    skipped_students = 0

    with db.cursor() as cursor:

        for student_id, event_ids in event_ids_by_student.items():

            prediction = prediction_map.get(student_id)

            if prediction is None:

                cursor.execute("""
                    UPDATE student_insert_events
                    SET status = 'SKIPPED',
                        processed_at = NOW()
                    WHERE id = ANY(%s)
                """, (event_ids,))

                skipped_students += 1
                continue

            record = record_map[student_id]

            risk_score = float(
                prediction["high_risk_probability"]
            )

            attendance = record["attendance_pct"]
            marks = record["internal_marks"]
            logins = record["lms_logins"]

            if (
                risk_score > 0.70
                or attendance < 70.0
                or marks < 45.0
            ):

                risk_level = "High"

                if risk_score < 0.70:
                    risk_score = max(risk_score, 0.75)

            elif risk_score >= 0.40:

                risk_level = "Medium"

            else:

                risk_level = "Low"

            top_factor = determine_top_risk_factor(
                attendance,
                marks,
                logins,
                risk_score
            )

            # Insert exactly one prediction per student.
            cursor.execute("""
                INSERT INTO risk_predictions (
                    student_id,
                    risk_score,
                    risk_level,
                    top_risk_factor,
                    predicted_at
                )
                VALUES (%s, %s, %s, %s, NOW())
            """, (
                student_id,
                round(risk_score, 3),
                risk_level,
                top_factor
            ))

            # Complete every event for this student in this batch.
            cursor.execute("""
                UPDATE student_insert_events
                SET status = 'PROCESSED',
                    processed_at = NOW()
                WHERE id = ANY(%s)
            """, (event_ids,))

            processed_students += 1

    logger.info(
        "Students processed: %s; students skipped: %s",
        processed_students,
        skipped_students
    )


# --------------------------------------------------
# 8. Main inference workflow
# --------------------------------------------------

def main():

    logger.info("University Retention inference started.")

    db = get_database_connection()

    batch_number = 0

    try:

        while True:

            # Each batch has its own transaction.
            with db.transaction():

                events = get_pending_events(db)

                if not events:

                    logger.info(
                        "No more pending events. Processing completed."
                    )
                    break

                batch_number += 1

                student_ids = sorted({
                    event[1] for event in events
                })

                logger.info(
                    "Batch %s: %s events; %s unique students",
                    batch_number,
                    len(events),
                    len(student_ids)
                )

                records = get_student_features(
                    db,
                    student_ids
                )

                if records:

                    predictions = call_azure_ml(records)

                else:

                    predictions = []

                save_predictions(
                    db,
                    events,
                    records,
                    predictions
                )

            # Transaction commits here.
            # Next loop processes the next batch.

        logger.info(
            "University Retention inference completed successfully."
        )

    except Exception:

        logger.exception(
            "Inference job failed. Current batch will be rolled back."
        )
        raise

    finally:

        db.close()


if __name__ == "__main__":
    main()


