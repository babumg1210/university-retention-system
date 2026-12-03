
import os
import logging
import uuid

from pathlib import Path
from dotenv import load_dotenv
from azure.storage.blob import BlobServiceClient, ContentSettings
from azure.core.exceptions import ResourceExistsError

logger = logging.getLogger(__name__)

# Load environment variables from azure_function_deploy/.env
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)

CONNECTION_STRING = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
CONTAINER_NAME = os.getenv(
    "AZURE_STORAGE_CONTAINER",
    "student-uploads"
)


def upload_csv_to_blob(filename: str, content: bytes) -> dict:

    if not CONNECTION_STRING:
        raise ValueError(
            "AZURE_STORAGE_CONNECTION_STRING is not configured"
        )

    if not filename or not filename.lower().endswith(".csv"):
        raise ValueError("Only CSV files are allowed")

    if not content:
        raise ValueError("Uploaded CSV file is empty")

    # Connect to Azure Storage
    service_client = BlobServiceClient.from_connection_string(
        CONNECTION_STRING
    )

    container_client = service_client.get_container_client(
        CONTAINER_NAME
    )

    # Create the container if it does not exist
    try:
        container_client.create_container()
    except ResourceExistsError:
        pass

    # Generate a unique Blob name while retaining the original filename
    safe_filename = Path(filename).name
    blob_name = f"{uuid.uuid4().hex}_{safe_filename}"

    blob_client = container_client.get_blob_client(blob_name)

    # Upload original CSV bytes
    blob_client.upload_blob(
        content,
        overwrite=False,
        content_settings=ContentSettings(
            content_type="text/csv"
        )
    )

    logger.info(
        "CSV uploaded to Azure Blob Storage: %s/%s",
        CONTAINER_NAME,
        blob_name
    )

    return {
        "container": CONTAINER_NAME,
        "blob_name": blob_name,
        "status": "uploaded"
    }
