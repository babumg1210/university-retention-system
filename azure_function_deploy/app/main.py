
"""
Main Application Entrypoint: FastAPI & Jinja2 Web Application

Integrates:
- PostgreSQL / SQLite Database
- Scikit-Learn ML Risk Engine
- Bootstrap 5 Dashboard
- Azure Blob Storage CSV Upload
- Azure Function Blob Trigger ETL
- LangGraph AI Advisor Agent
"""

import json
import logging
import pandas as pd

from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional, List

from fastapi import (
    FastAPI,
    Depends,
    Request,
    UploadFile,
    File,
    HTTPException,
    status,
)

from fastapi.responses import (
    HTMLResponse,
    RedirectResponse,
    FileResponse,
    JSONResponse,
)

from fastapi.templating import Jinja2Templates

from sqlalchemy.orm import Session

from app.database import (
    engine,
    get_db,
    init_db,
)

from app.blob_storage import upload_csv_to_blob

from app.models import (
    Student,
    AcademicLog,
    RiskPrediction,
    InterventionLog,
)

from app.schemas import (
    StudentResponse,
    KPISummary,
    PredictionBatchResponse,
    UploadResponse,
    IndividualPredictionRequest,
)

from etl.data_loader import load_csv_data

from ml_engine.predict import (
    run_batch_predictions,
    load_model_artifact,
    determine_top_risk_factor,
)

from ml_engine.train_model import (
    train_and_save_model,
    MODEL_FILE,
    FEATURE_NAMES,
)

from ai_agents.advisor_agent import run_advisor_agent


# -----------------------------------------------------------------------------
# Logging Configuration
# -----------------------------------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("RetentionApp")


# -----------------------------------------------------------------------------
# Base Directories
# -----------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"

ROOT_DIR = BASE_DIR.parent

SAMPLE_CSV_PATH = (
    ROOT_DIR / "etl" / "sample_students.csv"
)


# -----------------------------------------------------------------------------
# Application Lifespan
# -----------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    Initializes database tables on startup.
    """

    logger.info("Initializing database tables...")

    init_db()

    # Generate sample CSV if it does not exist
    if not SAMPLE_CSV_PATH.exists():

        try:

            from etl.generate_sample_data import generate_sample_dataset

            generate_sample_dataset(
                output_path=SAMPLE_CSV_PATH
            )

        except Exception as e:

            logger.warning(
                "Could not auto-generate sample dataset on startup: %s",
                e
            )

    yield

    logger.info("Application shutdown complete.")


# -----------------------------------------------------------------------------
# Initialize FastAPI Application
# -----------------------------------------------------------------------------

app = FastAPI(
    title="Intelligent Student Retention & Academic Risk Management System",
    description=(
        "Early-warning machine learning decision support system "
        "for university student retention."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# -----------------------------------------------------------------------------
# Configure Jinja2 Templates
# -----------------------------------------------------------------------------

templates = Jinja2Templates(
    directory=str(TEMPLATES_DIR)
)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def compute_kpi_metrics(students: List[Student]) -> dict:
    """
    Computes summary KPI indicators across the active student cohort.
    """

    total = len(students)

    if total == 0:

        return {
            "total_students": 0,
            "high_risk_count": 0,
            "medium_risk_count": 0,
            "low_risk_count": 0,
            "unassessed_count": 0,
            "avg_attendance": 0.0,
            "avg_internal_marks": 0.0,
            "high_risk_pct": 0.0,
        }

    high_risk = 0
    med_risk = 0
    low_risk = 0
    unassessed = 0

    attendance_values = []
    marks_values = []

    for s in students:

        pred = s.latest_risk_prediction

        if pred:

            if pred.risk_level == "High":
                high_risk += 1

            elif pred.risk_level == "Medium":
                med_risk += 1

            elif pred.risk_level == "Low":
                low_risk += 1

            else:
                unassessed += 1

        else:
            unassessed += 1

        log = s.latest_academic_log

        if log:

            attendance_values.append(
                log.attendance_pct
            )

            marks_values.append(
                log.internal_marks
            )

    avg_att = (
        round(
            sum(attendance_values) / len(attendance_values),
            1
        )
        if attendance_values else 0.0
    )

    avg_marks = (
        round(
            sum(marks_values) / len(marks_values),
            1
        )
        if marks_values else 0.0
    )

    high_pct = round(
        (high_risk / total) * 100,
        1
    )

    return {
        "total_students": total,
        "high_risk_count": high_risk,
        "medium_risk_count": med_risk,
        "low_risk_count": low_risk,
        "unassessed_count": unassessed,
        "avg_attendance": avg_att,
        "avg_internal_marks": avg_marks,
        "high_risk_pct": high_pct,
    }


def format_student_table_items(students: List[Student]) -> list:
    """
    Transforms SQLAlchemy Student models into flattened dictionaries
    for robust Jinja2 rendering.
    """

    items = []

    for s in students:

        log = s.latest_academic_log
        pred = s.latest_risk_prediction
        intervention = s.latest_intervention

        items.append({

            "student_id": s.student_id,

            "name": s.name,

            "department": s.department,

            "enrollment_year": s.enrollment_year,

            "scholarship_status": s.scholarship_status,

            "attendance_pct": (
                float(log.attendance_pct) if log else None
            ),

            "internal_marks": (
                float(log.internal_marks) if log else None
            ),

            "lms_logins": (
                int(log.lms_logins) if log else None
            ),

            "risk_score": (
                float(pred.risk_score) if pred else None
            ),

            "risk_level": (
                pred.risk_level if pred else "Unassessed"
            ),

            "top_risk_factor": (
                pred.top_risk_factor
                if pred else "Pending Prediction"
            ),

            "predicted_at": (
                pred.predicted_at if pred else None
            ),

            "has_intervention": bool(intervention),

            "intervention_id": (
                intervention.id if intervention else None
            ),

            "intervention_status": (
                intervention.status if intervention else None
            ),
        })

    return items


# =============================================================================
# FRONTEND ROUTES (HTML / JINJA2)
# =============================================================================


# -----------------------------------------------------------------------------
# 1. Dashboard
# -----------------------------------------------------------------------------

@app.get(
    "/",
    response_class=HTMLResponse,
    summary="Academic Retention Dashboard",
)
def dashboard_view(
    request: Request,
    message: Optional[str] = None,
    alert_type: Optional[str] = "success",
    db: Session = Depends(get_db),
):

    students = db.query(Student).all()

    kpi = compute_kpi_metrics(students)

    student_items = format_student_table_items(students)

    departments = sorted(
        list({s.department for s in students})
    )

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "students": student_items,
            "kpi": kpi,
            "departments": departments,
            "message": message,
            "alert_type": alert_type,
        },
    )


# -----------------------------------------------------------------------------
# 2. CSV Upload Page
# -----------------------------------------------------------------------------

@app.get(
    "/upload",
    response_class=HTMLResponse,
    summary="CSV Ingestion Page",
)
def upload_page_view(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="upload.html",
        context={},
    )


# -----------------------------------------------------------------------------
# 3. Upload CSV to Azure Blob Storage
# -----------------------------------------------------------------------------

@app.post(
    "/upload",
    summary="Upload CSV File to Azure Blob Storage",
)
async def handle_csv_upload(
    file: UploadFile = File(...),
):
    """
    Receives CSV from React frontend.

    Step 1: Validate CSV filename.
    Step 2: Read uploaded CSV bytes.
    Step 3: Upload CSV to Azure Blob Storage.
    Step 4: Azure Function Blob Trigger detects the new file.
    Step 5: Azure Function executes ETL asynchronously.

    This endpoint does not directly execute ETL.
    """

    if (
        not file.filename
        or not file.filename.lower().endswith(".csv")
    ):

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please upload a valid CSV file."
        )

    try:

        contents = await file.read()

        if not contents:

            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded CSV file is empty."
            )

        result = upload_csv_to_blob(
            filename=file.filename,
            content=contents
        )

        logger.info(
            "CSV uploaded successfully to Azure Blob Storage: %s/%s",
            result["container"],
            result["blob_name"]
        )

        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content={

                "status": "uploaded",

                "message": (
                    "CSV uploaded successfully to Azure Blob Storage. "
                    "Azure Function will process it asynchronously."
                ),

                "container": result["container"],

                "blob_name": result["blob_name"],
            }
        )

    except HTTPException:
        raise

    except Exception as e:

        logger.exception(
            "Azure Blob upload failed"
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Blob upload failed: {str(e)}"
        )

    finally:

        await file.close()


# -----------------------------------------------------------------------------
# 4. Download Sample CSV Dataset
# -----------------------------------------------------------------------------

@app.get(
    "/download-sample",
    summary="Download Sample CSV Dataset",
)
def download_sample_csv():

    if not SAMPLE_CSV_PATH.exists():

        from etl.generate_sample_data import generate_sample_dataset

        generate_sample_dataset(
            output_path=SAMPLE_CSV_PATH
        )

    return FileResponse(
        path=str(SAMPLE_CSV_PATH),
        filename="sample_students.csv",
        media_type="text/csv",
    )


# =============================================================================
# REST API ENDPOINTS
# =============================================================================


# -----------------------------------------------------------------------------
# 1. Batch Student Risk Prediction
# -----------------------------------------------------------------------------

@app.post(
    "/api/run-predictions",
    response_model=PredictionBatchResponse,
    tags=["Machine Learning"],
    summary="Trigger AI Risk Prediction Engine",
)
def api_run_predictions(
    db: Session = Depends(get_db)
):

    try:

        result = run_batch_predictions(db)

        return PredictionBatchResponse(
            status=result["status"],
            total_processed=result.get("total_processed", 0),
            high_risk=result.get("high_risk", 0),
            medium_risk=result.get("medium_risk", 0),
            low_risk=result.get("low_risk", 0),
            message=result.get(
                "message",
                "Scoring completed."
            ),
        )

    except Exception as e:

        logger.exception(
            "Error during batch prediction"
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction Engine failed: {str(e)}",
        )


# -----------------------------------------------------------------------------
# 2. Individual Student Risk Prediction
# -----------------------------------------------------------------------------

@app.post(
    "/api/predict",
    tags=["Machine Learning"],
    summary="Predict Academic Risk for an Individual Student",
)
def api_predict_individual(
    request: IndividualPredictionRequest,
):

    try:

        artifact = load_model_artifact()

        model = artifact["model"]

        scholarship_encoded = (
            1 if request.scholarship_status == "Yes" else 0
        )

        input_data = pd.DataFrame(
            [[
                request.attendance_pct,
                request.internal_marks,
                request.lms_logins,
                scholarship_encoded,
            ]],
            columns=FEATURE_NAMES,
        )

        risk_score = float(
            model.predict_proba(input_data)[0][1]
        )

        attendance = request.attendance_pct
        marks = request.internal_marks
        logins = request.lms_logins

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
            risk_score,
        )

        return {
            "status": "success",
            "risk_score": round(risk_score, 3),
            "risk_percentage": round(risk_score * 100, 2),
            "risk_level": risk_level,
            "top_risk_factor": top_factor,
            "message": (
                "Individual student risk prediction "
                "completed successfully."
            ),
        }

    except Exception as e:

        logger.exception(
            "Individual prediction failed"
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Individual prediction failed: {str(e)}",
        )


# -----------------------------------------------------------------------------
# 3. Train Random Forest Model
# -----------------------------------------------------------------------------

@app.post(
    "/api/train-model",
    tags=["Machine Learning"],
    summary="Retrain Random Forest Risk Model",
)
def api_train_model():

    try:

        artifact = train_and_save_model()

        return {
            "status": "success",
            "message": "Model retrained and saved successfully.",
            "accuracy": artifact["accuracy"],
            "roc_auc": artifact["roc_auc"],
            "feature_importances": artifact["feature_importances"],
            "primary_risk_driver": artifact["primary_risk_driver"],
            "trained_at": artifact["trained_at"],
        }

    except Exception as e:

        logger.exception(
            "Model retraining failed"
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Retraining failed: {str(e)}",
        )


# -----------------------------------------------------------------------------
# 4. KPI Statistics
# -----------------------------------------------------------------------------

@app.get(
    "/api/kpi",
    response_model=KPISummary,
    tags=["Analytics"],
    summary="Get Cohort KPI Statistics",
)
def api_get_kpis(
    db: Session = Depends(get_db)
):

    students = db.query(Student).all()

    kpi = compute_kpi_metrics(students)

    return KPISummary(**kpi)


# -----------------------------------------------------------------------------
# 5. List All Students
# -----------------------------------------------------------------------------

@app.get(
    "/api/students",
    tags=["Analytics"],
    summary="List All Students With Academic Indicators",
)
def api_list_students(
    db: Session = Depends(get_db)
):

    students = db.query(Student).all()

    return format_student_table_items(students)


# -----------------------------------------------------------------------------
# 6. Seed Sample Database
# -----------------------------------------------------------------------------

@app.get(
    "/api/seed-sample",
    tags=["Utility"],
    summary="Seed Database with 200 Sample Students",
)
def api_seed_sample(
    db: Session = Depends(get_db)
):
    """
    Seeds the database with sample students and runs batch predictions.
    """

    if not SAMPLE_CSV_PATH.exists():

        from etl.generate_sample_data import generate_sample_dataset

        generate_sample_dataset(
            output_path=SAMPLE_CSV_PATH
        )

    load_result = load_csv_data(
        SAMPLE_CSV_PATH,
        db,
    )

    pred_result = run_batch_predictions(db)

    return RedirectResponse(
        url=(
            f"/?message=Database+seeded+with+"
            f"{load_result['total_records']}+students."
            "+Predictions+executed+successfully!"
            "&alert_type=success"
        ),
        status_code=status.HTTP_303_SEE_OTHER,
    )


# =============================================================================
# AI ADVISOR AGENT ENDPOINTS (PHASE 3)
# =============================================================================


# -----------------------------------------------------------------------------
# 7. Generate AI Recovery Plan
# -----------------------------------------------------------------------------

@app.post(
    "/api/students/{student_id}/generate-plan",
    tags=["AI Advisor Agent"],
    summary="Generate AI Academic Recovery Plan via LangGraph Workflow",
)
def api_generate_recovery_plan(
    student_id: str,
    db: Session = Depends(get_db),
):

    try:

        result = run_advisor_agent(
            student_id,
            db=db,
        )

        if result.get("status") == "error":

            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=result.get(
                    "message",
                    f"Failed to generate recovery plan for {student_id}",
                ),
            )

        return result

    except HTTPException:
        raise

    except Exception as e:

        logger.exception(
            "Error executing AI Advisor Agent for %s",
            student_id
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"AI Advisor Agent execution failed: {str(e)}",
        )


# -----------------------------------------------------------------------------
# 8. Get Latest AI Recovery Plan
# -----------------------------------------------------------------------------

@app.get(
    "/api/students/{student_id}/latest-plan",
    tags=["AI Advisor Agent"],
    summary="Get Most Recent AI Recovery Plan For Student",
)
def api_get_latest_recovery_plan(
    student_id: str,
    db: Session = Depends(get_db),
):

    intervention = (
        db.query(InterventionLog)
        .filter(
            InterventionLog.student_id == student_id
        )
        .order_by(
            InterventionLog.created_at.desc()
        )
        .first()
    )

    if not intervention:

        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"No previous intervention plan found "
                f"for student {student_id}"
            ),
        )

    try:

        parsed_payload = (
            json.loads(intervention.ai_recovery_plan)
            if intervention.ai_recovery_plan
            else {}
        )

    except Exception:

        parsed_payload = {
            "raw_plan": intervention.ai_recovery_plan
        }

    return {
        "status": "success",
        "student_id": student_id,
        "intervention_id": intervention.id,
        "intervention_status": intervention.status,
        "created_at": (
            intervention.created_at.isoformat()
            if intervention.created_at
            else None
        ),
        "advisor_notes": intervention.advisor_notes,
        "plan_data": parsed_payload,
    }
