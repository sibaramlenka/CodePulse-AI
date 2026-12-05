
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_repository_summary_success(monkeypatch):
    def mock_summary(repository_path, max_commits):
        return {
            "repository": repository_path,
            "total_commits_analyzed": 2,
            "average_risk_percentage": 45.5,
            "risk_distribution": {
                "high": 0,
                "medium": 1,
                "low": 1
            },
            "highest_risk_commits": [],
            "successful": 2,
            "failed": 0,
            "status": "success"
        }

    monkeypatch.setattr(
        "backend.main.predict_repository_summary",
        mock_summary
    )

    response = client.post(
        "/repository-summary",
        json={
            "repository_path": str(PROJECT_ROOT),
            "max_commits": 20
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"
    assert data["total_commits_analyzed"] == 2
    assert data["average_risk_percentage"] == 45.5
    assert data["successful"] == 2
    assert data["failed"] == 0


def test_repository_summary_invalid_path():
    nonexistent_path = PROJECT_ROOT / "nonexistent-repo"

    response = client.post(
        "/repository-summary",
        json={
            "repository_path": str(nonexistent_path),
            "max_commits": 20
        }
    )

    assert response.status_code == 404


def test_repository_summary_forbidden_path():
    outside_path = PROJECT_ROOT.parent

    response = client.post(
        "/repository-summary",
        json={
            "repository_path": str(outside_path),
            "max_commits": 20
        }
    )

    assert response.status_code == 403


def test_repository_summary_invalid_max_commits():
    response = client.post(
        "/repository-summary",
        json={
            "repository_path": str(PROJECT_ROOT),
            "max_commits": 0
        }
    )

    assert response.status_code == 422


def test_repository_summary_max_commits_exceeded():
    response = client.post(
        "/repository-summary",
        json={
            "repository_path": str(PROJECT_ROOT),
            "max_commits": 51
        }
    )

    assert response.status_code == 422


def test_repository_summary_prediction_failure(monkeypatch):
    def mock_summary(repository_path, max_commits):
        raise RuntimeError("Simulated model failure")

    monkeypatch.setattr(
        "backend.main.predict_repository_summary",
        mock_summary
    )

    response = client.post(
        "/repository-summary",
        json={
            "repository_path": str(PROJECT_ROOT),
            "max_commits": 20
        }
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Unable to generate repository summary"
    )
