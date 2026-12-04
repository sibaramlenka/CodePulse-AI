
import time
import subprocess
from pathlib import Path

from fastapi import FastAPI, Request, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from backend.schemas import (
    CommitFeatureRequest,
    GitCommitRequest,
    BatchGitCommitRequest,
    RepositorySummaryRequest
)

from backend.prediction_service import predict_commit_risk
from backend.explanation_service import explain_commit_risk
from backend.batch_prediction_service import predict_batch_commits
from backend.repository_summary_service import predict_repository_summary
from backend.logger import logger

from src.git_hybrid_pipeline import analyze_git_commit


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

GIT_VALIDATION_TIMEOUT = 30


# ==================================================
# 2. FASTAPI APPLICATION
# ==================================================

app = FastAPI(
    title="CodePulse AI",
    description=(
        "AI-powered software commit risk prediction "
        "using CodeBERT, Hybrid XGBoost and SHAP"
    ),
    version="1.0.0"
)


# ==================================================
# 3. REQUEST LOGGING MIDDLEWARE
# ==================================================

@app.middleware("http")
async def log_requests(request: Request, call_next):

    start_time = time.perf_counter()

    logger.info(
        "API request started | Method: %s | Endpoint: %s",
        request.method,
        request.url.path
    )

    try:

        response = await call_next(request)

        processing_time = time.perf_counter() - start_time

        logger.info(
            "API request completed | Method: %s | "
            "Endpoint: %s | Status: %d | "
            "Processing time: %.4f seconds",
            request.method,
            request.url.path,
            response.status_code,
            processing_time
        )

        return response

    except Exception:

        processing_time = time.perf_counter() - start_time

        logger.exception(
            "API request failed | Method: %s | "
            "Endpoint: %s | Processing time: %.4f seconds",
            request.method,
            request.url.path,
            processing_time
        )

        raise


# ==================================================
# 4. VALIDATION EXCEPTION HANDLER
# ==================================================

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError
):

    logger.warning(
        "Input validation failed | Method: %s | Endpoint: %s",
        request.method,
        request.url.path
    )

    errors = []

    for error in exc.errors():

        errors.append({
            "location": error["loc"],
            "message": error["msg"],
            "type": error["type"]
        })

    return JSONResponse(
        status_code=422,
        content={
            "status": "error",
            "message": "Input validation failed",
            "details": errors
        }
    )


# ==================================================
# 5. HOME ENDPOINT
# ==================================================

@app.get("/")
def home():

    return {
        "message": "Welcome to CodePulse AI",
        "application": "CodePulse AI",
        "status": "API is running"
    }


# ==================================================
# 6. HEALTH CHECK
# ==================================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "application": "CodePulse AI"
    }


# ==================================================
# 7. HYBRID MODEL PREDICTION
# ==================================================

@app.post("/predict")
def predict_commit(request: CommitFeatureRequest):

    try:

        risk = predict_commit_risk(request.features)

        return {
            "message": "Prediction completed successfully",
            "predicted_bug_risk": risk,
            "feature_count": len(request.features),
            "model": "Hybrid XGBoost",
            "status": "success"
        }

    except Exception:

        logger.exception(
            "Precomputed feature prediction failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to generate prediction"
        )


# ==================================================
# 8. SHAP EXPLANATION
# ==================================================

@app.post("/explain")
def explain_commit(request: CommitFeatureRequest):

    try:

        result = explain_commit_risk(request.features)

        return {
            "message": "Explanation generated successfully",
            **result,
            "status": "success"
        }

    except Exception:

        logger.exception(
            "Commit explanation failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to generate explanation"
        )


# ==================================================
# 9. GIT-BASED HYBRID PREDICTION
# ==================================================

@app.post("/predict-git")
def predict_git_commit(request: GitCommitRequest):

    # STEP 1: Resolve repository path.

    try:

        repository_path = Path(
            request.repository_path
        ).resolve()

    except (OSError, ValueError):

        raise HTTPException(
            status_code=400,
            detail="Invalid repository path"
        )

    # STEP 2: Restrict repository access.

    if not repository_path.is_relative_to(PROJECT_ROOT):

        logger.warning(
            "Rejected repository outside project directory: %s",
            repository_path
        )

        raise HTTPException(
            status_code=403,
            detail="Repository path is outside the allowed directory"
        )

    # STEP 3: Check repository path.

    if not repository_path.exists():

        raise HTTPException(
            status_code=400,
            detail="Repository path does not exist"
        )

    if not repository_path.is_dir():

        raise HTTPException(
            status_code=400,
            detail="Repository path must be a directory"
        )

    # STEP 4: Validate Git commit reference.

    try:

        commit_check = subprocess.run(
            [
                "git",
                "-C",
                str(repository_path),
                "rev-parse",
                "--verify",
                "--end-of-options",
                f"{request.commit_hash}^{{commit}}"
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=GIT_VALIDATION_TIMEOUT
        )

    except subprocess.TimeoutExpired:

        logger.warning(
            "Git commit validation timed out: %s",
            repository_path
        )

        raise HTTPException(
            status_code=504,
            detail="Git commit validation timed out"
        )

    except OSError:

        logger.exception(
            "Unable to execute Git validation"
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to execute Git validation"
        )

    # STEP 5: Handle invalid commit reference.

    if commit_check.returncode != 0:

        logger.warning(
            "Invalid commit hash or commit reference: %s",
            request.commit_hash
        )

        raise HTTPException(
            status_code=400,
            detail="Invalid commit hash or commit reference"
        )

    validated_commit_hash = commit_check.stdout.strip()

    if not validated_commit_hash:

        raise HTTPException(
            status_code=400,
            detail="Unable to resolve the requested Git commit"
        )

    # STEP 6: Run hybrid analysis.

    try:

        logger.info(
            "Starting Git commit analysis | Repository: %s | Commit: %s",
            repository_path,
            validated_commit_hash
        )

        result = analyze_git_commit(
            repository_path=str(repository_path),
            commit_hash=validated_commit_hash
        )

        logger.info(
            "Git commit analysis completed successfully"
        )

        return {
            "message": "Git commit analysis completed successfully",
            **result,
            "status": "success"
        }

    except TimeoutError:

        logger.warning(
            "Git commit analysis timed out | Repository: %s | Commit: %s",
            repository_path,
            validated_commit_hash
        )

        raise HTTPException(
            status_code=504,
            detail="Git commit analysis timed out"
        )

    except Exception:

        logger.exception(
            "Git commit analysis failed | Repository: %s | Commit: %s",
            repository_path,
            validated_commit_hash
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to analyze the Git commit"
        )


# ==================================================
# 10. MODEL INFORMATION
# ==================================================

@app.get("/model-info")
def model_info():

    return {
        "model_name": "CodePulse Hybrid XGBoost",

        "architecture": "CodeBERT + XGBoost",

        "input_features": {
            "total": 781,
            "codebert_embeddings": 768,
            "numerical_features": 13
        },

        "evaluation_metrics": {
            "test_pr_auc": 0.4025,
            "test_roc_auc": 0.8093,
            "test_precision": 0.3288,
            "test_recall": 0.6377,
            "test_f1": 0.4339
        },

        "risk_thresholds": {
            "high": 0.70,
            "medium": 0.40
        },

        "status": "loaded"
    }


# ==================================================
# 11. BATCH GIT COMMIT PREDICTION
# ==================================================

@app.post("/predict-batch")
def predict_batch(request: BatchGitCommitRequest):

    # STEP 1: Resolve repository path.

    try:

        repository_path = Path(
            request.repository_path
        ).resolve()

    except (OSError, ValueError):

        raise HTTPException(
            status_code=400,
            detail="Invalid repository path"
        )

    # STEP 2: Restrict repository access.

    if not repository_path.is_relative_to(PROJECT_ROOT):

        logger.warning(
            "Rejected batch repository outside project directory: %s",
            repository_path
        )

        raise HTTPException(
            status_code=403,
            detail="Repository path is outside the allowed directory"
        )

    # STEP 3: Check repository existence.

    if not repository_path.exists():

        raise HTTPException(
            status_code=404,
            detail="Repository path does not exist"
        )

    if not repository_path.is_dir():

        raise HTTPException(
            status_code=400,
            detail="Repository path must be a directory"
        )

    # STEP 4: Process batch commits.

    try:

        logger.info(
            "Starting batch prediction | Repository: %s | "
            "Number of commits: %d",
            repository_path,
            len(request.commit_hashes)
        )

        result = predict_batch_commits(
            repository_path=str(repository_path),
            commit_hashes=request.commit_hashes
        )

        logger.info(
            "Batch prediction completed | Status: %s | "
            "Successful: %d | Failed: %d",
            result["status"],
            result["successful"],
            result["failed"]
        )

        return {
            "message": "Batch prediction completed",
            **result
        }

    except TimeoutError:

        logger.warning(
            "Batch Git analysis timed out | Repository: %s",
            repository_path
        )

        raise HTTPException(
            status_code=504,
            detail="Batch Git analysis timed out"
        )

    except Exception:

        logger.exception(
            "Batch commit prediction failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to process batch predictions"
        )


# ==================================================
# 12. REPOSITORY SUMMARY
# ==================================================

@app.post("/repository-summary")
def repository_summary(request: RepositorySummaryRequest):

    # STEP 1: Resolve repository path.

    try:

        repository_path = Path(
            request.repository_path
        ).resolve()

    except (OSError, ValueError):

        raise HTTPException(
            status_code=400,
            detail="Invalid repository path"
        )

    # STEP 2: Restrict repository access.

    if not repository_path.is_relative_to(PROJECT_ROOT):

        logger.warning(
            "Rejected repository outside project directory: %s",
            repository_path
        )

        raise HTTPException(
            status_code=403,
            detail="Repository path is outside the allowed directory"
        )

    # STEP 3: Check repository existence.

    if not repository_path.exists():

        raise HTTPException(
            status_code=404,
            detail="Repository path does not exist"
        )

    if not repository_path.is_dir():

        raise HTTPException(
            status_code=400,
            detail="Repository path must be a directory"
        )

    # STEP 4: Generate repository summary.

    try:

        logger.info(
            "Starting repository summary | Repository: %s | "
            "Maximum commits: %d",
            repository_path,
            request.max_commits
        )

        result = predict_repository_summary(
            repository_path=str(repository_path),
            max_commits=request.max_commits
        )

        logger.info(
            "Repository summary completed | Status: %s | "
            "Successful: %d | Failed: %d",
            result["status"],
            result["successful"],
            result["failed"]
        )

        return {
            "message": "Repository summary generated successfully",
            **result
        }

    except TimeoutError:

        logger.warning(
            "Repository summary timed out | Repository: %s",
            repository_path
        )

        raise HTTPException(
            status_code=504,
            detail="Repository analysis timed out"
        )

    except ValueError as error:

        logger.warning(
            "Repository summary validation failed: %s",
            error
        )

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:

        logger.exception(
            "Repository summary generation failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to generate repository summary"
        )
