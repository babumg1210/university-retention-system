import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv

# Load local .env from the project root, if available.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")


def get_database_url():
    # Local execution: use DATABASE_URL from .env.
    database_url = os.getenv("DATABASE_URL")

    if database_url:
        return database_url

    # Azure ML execution: retrieve the secret using managed identity.
    from azure.identity import ManagedIdentityCredential
    from azure.keyvault.secrets import SecretClient

    vault_url = os.environ.get("KEY_VAULT_URL")

    if not vault_url:
        raise ValueError("KEY_VAULT_URL environment variable is missing.")

    credential = ManagedIdentityCredential()

    secret_client = SecretClient(
        vault_url=vault_url,
        credential=credential
    )

    secret = secret_client.get_secret("database-url")

    return secret.value


def get_engine():

    database_url = get_database_url()

    return create_engine(
        database_url,
        pool_pre_ping=True
    )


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

        print("Database connection successful!")
        print("Total records:", len(df))
        print("Unique students:", df["student_id"].nunique())

    except Exception as e:
        print("Database connection error:", str(e))
        raise
