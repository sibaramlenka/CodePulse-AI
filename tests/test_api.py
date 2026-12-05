
from pathlib import Path
import subprocess

import pytest
from fastapi.testclient import TestClient

from backend.main import app


# --------------------------------------------------
# 1. TEST CONFIGURATION
# --------------------------------------------------

client = TestClient(app)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------
# 2. HOME ENDPOINT TEST
# --------------------------------------------------

def test_home_endpoint():

    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["application"] == "CodePulse AI"
    assert data["status"] == "API is running"


# --------------------------------------------------
# 3. HEALTH CHECK TEST
# --------------------------------------------------

def test_health_endpoint():

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"


# --------------------------------------------------
# 4. MODEL INFORMATION TEST
# --------------------------------------------------

def test_model_info_endpoint():

    response = client.get("/model-info")

    assert response.status_code == 200

    data = response.json()

    assert data["architecture"] == "CodeBERT + XGBoost"

    assert data["input_features"]["total"] == 781

    assert data["input_features"]["codebert_embeddings"] == 768

    assert data["input_features"]["numerical_features"] == 13


# --------------------------------------------------
# 5. VALID PREDICTION TEST
# --------------------------------------------------

@pytest.mark.integration
def test_valid_prediction():

    features = [0.0] * 781

    response = client.post(
        "/predict",
        json={
            "features": features
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"

    assert data["feature_count"] == 781

    assert 0 <= data["predicted_bug_risk"] <= 1


# --------------------------------------------------
# 6. EXPLANATION ENDPOINT TEST
# --------------------------------------------------

@pytest.mark.integration
def test_explanation_endpoint():

    features = [0.0] * 781

    response = client.post(
        "/explain",
        json={
            "features": features
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"

    assert "risk_increasing_factors" in data

    assert "risk_decreasing_factors" in data


# --------------------------------------------------
# 7. INVALID EXPLANATION INPUT TEST
# --------------------------------------------------

def test_invalid_explanation():

    features = [0.0] * 100

    response = client.post(
        "/explain",
        json={
            "features": features
        }
    )

    assert response.status_code == 422


# --------------------------------------------------
# 8. VALID GIT PREDICTION TEST
# --------------------------------------------------

@pytest.mark.integration
def test_valid_git_prediction():

    response = client.post(
        "/predict-git",
        json={
            "repository_path": str(PROJECT_ROOT),
            "commit_hash": "HEAD"
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"

    assert data["feature_count"] == 781

    assert 0 <= data["predicted_bug_risk"] <= 1

    assert data["risk_level"] in [
        "Low",
        "Medium",
        "High"
    ]


# --------------------------------------------------
# 9. REPOSITORY OUTSIDE PROJECT TEST
# --------------------------------------------------

def test_git_repository_outside_project():

    outside_path = PROJECT_ROOT.parent

    response = client.post(
        "/predict-git",
        json={
            "repository_path": str(outside_path),
            "commit_hash": "HEAD"
        }
    )

    assert response.status_code == 403


# --------------------------------------------------
# 10. NONEXISTENT REPOSITORY TEST
# --------------------------------------------------

def test_nonexistent_git_repository():

    nonexistent_path = (
        PROJECT_ROOT / "nonexistent_repository"
    )

    response = client.post(
        "/predict-git",
        json={
            "repository_path": str(nonexistent_path),
            "commit_hash": "HEAD"
        }
    )

    assert response.status_code == 400


# --------------------------------------------------
# 11. INVALID GIT COMMIT TEST
# --------------------------------------------------

def test_invalid_git_commit():

    response = client.post(
        "/predict-git",
        json={
            "repository_path": str(PROJECT_ROOT),
            "commit_hash": "invalid_commit_sha_12345"
        }
    )

    assert response.status_code == 400

    assert response.json()["detail"] == (
        "Invalid commit hash or commit reference"
    )


# --------------------------------------------------
# 12. EMPTY REPOSITORY PATH TEST
# --------------------------------------------------

def test_empty_git_repository_path():

    response = client.post(
        "/predict-git",
        json={
            "repository_path": "",
            "commit_hash": "HEAD"
        }
    )

    assert response.status_code == 422


# --------------------------------------------------
# 13. GIT VALIDATION TIMEOUT TEST
# --------------------------------------------------

def test_git_validation_timeout(monkeypatch):

    def simulate_timeout(*args, **kwargs):

        raise subprocess.TimeoutExpired(
            cmd="git rev-parse",
            timeout=30
        )

    monkeypatch.setattr(
        "backend.main.subprocess.run",
        simulate_timeout
    )

    response = client.post(
        "/predict-git",
        json={
            "repository_path": str(PROJECT_ROOT),
            "commit_hash": "HEAD"
        }
    )

    assert response.status_code == 504

    assert response.json()["detail"] == (
        "Git commit validation timed out"
    )


# --------------------------------------------------
# 14. GIT ANALYSIS TIMEOUT TEST
# --------------------------------------------------

def test_git_analysis_timeout(monkeypatch):

    # Simulate successful Git commit validation.
    def simulate_successful_validation(*args, **kwargs):

        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout="a" * 40 + "\n",
            stderr=""
        )

    # Simulate a timeout during the actual analysis pipeline.
    def simulate_analysis_timeout(*args, **kwargs):

        raise TimeoutError(
            "Git command execution timed out"
        )

    monkeypatch.setattr(
        "backend.main.subprocess.run",
        simulate_successful_validation
    )

    monkeypatch.setattr(
        "backend.main.analyze_git_commit",
        simulate_analysis_timeout
    )

    response = client.post(
        "/predict-git",
        json={
            "repository_path": str(PROJECT_ROOT),
            "commit_hash": "HEAD"
        }
    )

    assert response.status_code == 504

    assert response.json()["detail"] == (
        "Git commit analysis timed out"
    )
