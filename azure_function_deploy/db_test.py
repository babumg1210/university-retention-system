
import os
import logging
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

# Configure logging
logging.basicConfig(level=logging.INFO)

# Load .env from project root
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

def main():

    try:
        # Read database connection string
        database_url = os.getenv("DATABASE_URL")

        if not database_url:
            raise ValueError("DATABASE_URL is not configured")

        print("DATABASE_URL loaded successfully")

        # Create SQLAlchemy engine
        engine = create_engine(
            database_url,
            connect_args={"connect_timeout": 10},
            pool_pre_ping=True
        )

        # Test PostgreSQL connection
        with engine.connect() as connection:

            result = connection.execute(
                text("SELECT version();")
            )

            version = result.fetchone()

            print("PostgreSQL connection successful!")
            print("Database version:", version[0])

        engine.dispose()

    except Exception:
        logging.exception("PostgreSQL connection failed")
        raise


if __name__ == "__main__":
    main()
