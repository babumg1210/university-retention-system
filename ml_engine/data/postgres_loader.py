
import os
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv

from pathlib import Path

load_dotenv(dotenv_path=Path(__file__).with_name(".env"))


def get_engine():

    database_url = os.environ["DATABASE_URL"]

    return create_engine(database_url)


def load_student_data():

    engine = get_engine()

    query = """
        SELECT DISTINCT ON (s.student_id)
            s.student_id,
            s.scholarship_status,
            al.attendance_pct,
            al.internal_marks,
            al.lms_logins,
            al.recorded_date
        FROM public.students s
        JOIN public.academic_logs al
            ON s.student_id = al.student_id
        ORDER BY
            s.student_id,
            al.recorded_date DESC
    """

    with engine.connect() as connection:
        df = pd.read_sql(query, connection)

    return df


if __name__ == "__main__":

    print("Connecting to Azure PostgreSQL...")

    try:
        df = load_student_data()

        print("\nDatabase connection successful!")
        print("\nStudent records:")
        print(df.head(10))

        print("\nTotal records:", len(df))
        print("Unique students:", df["student_id"].nunique())

    except Exception as e:
        print("Error:", e)
