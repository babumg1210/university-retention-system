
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
