import os
import logging
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.engine import make_url

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Project root directory
ROOT_DIR = Path(__file__).resolve().parent.parent

# Load local environment variables
env_path = ROOT_DIR / ".env"
load_dotenv(env_path, override=False)

# Read PostgreSQL connection URL
DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL environment variable is missing")

if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace(
        "postgres://", "postgresql://", 1
    )

if not DATABASE_URL.startswith("postgresql"):
    raise ValueError("Only PostgreSQL is supported.")

# Validate the database target
db_url = make_url(DATABASE_URL)

if db_url.database != "postgres":
    raise ValueError(
        "Incorrect database configured. Expected PostgreSQL database: postgres"
    )

logger.info(
    "PostgreSQL target: host=%s database=%s port=%s",
    db_url.host,
    db_url.database,
    db_url.port
)

# Create database engine
engine = create_engine(
    DATABASE_URL,
    echo=False,
    pool_pre_ping=True,
    pool_recycle=1800,
    connect_args={"sslmode": "require"}
)

# Create database session
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

# SQLAlchemy Base
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    from app import models

    Base.metadata.create_all(bind=engine)

    logger.info(
        "PostgreSQL database initialized successfully: %s",
        db_url.database
    )
