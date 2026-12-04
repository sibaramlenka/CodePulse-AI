
import subprocess

import pytest
from pydantic import ValidationError
from unittest.mock import patch

from backend.batch_prediction_service import predict_batch_commits
from backend.schemas import BatchGitCommitRequest


REPOSITORY_PATH = "C:/Users/Sibar/CodePulse-AI"


def mock_commit_analysis(repository_path, commit_hash):
    """Return a predictable mock prediction."""

    return {
        "risk_percentage": 41.03,
        "risk_level": "Medium",
        "predicted_bug_risk": 0.4103
    }


def test_batch_prediction_success():
    """All valid commits should be predicted successfully."""

    with patch(
        "backend.batch_prediction_service.run_git_command",
        return_value="abc123"
    ), patch(
        "backend.batch_prediction_service.analyze_git_commit",
        side_effect=mock_commit_analysis
    ):

        result = predict_batch_commits(
            REPOSITORY_PATH,
            ["HEAD"]
        )

    assert result["status"] == "success"
    assert result["total_commits"] == 1
    assert result["successful"] == 1
    assert result["failed"] == 0
    assert result["results"][0]["status"] == "success"
    assert result["results"][0]["resolved_commit"] == "abc123"


def test_batch_prediction_invalid_commit():
    """An invalid Git reference should return a clean error."""

    with patch(
        "backend.batch_prediction_service.run_git_command",
        side_effect=subprocess.CalledProcessError(
            128,
            "git"
        )
    ):

        result = predict_batch_commits(
            REPOSITORY_PATH,
            ["INVALID_COMMIT"]
        )

    assert result["status"] == "failed"
    assert result["successful"] == 0
    assert result["failed"] == 1
    assert result["results"][0]["error"] == "Invalid commit reference"


def test_batch_prediction_partial_success():
    """Valid and invalid commits should produce partial success."""

    def validate_commit(repository_path, command):

        commit_reference = command[-1]

        if "INVALID" in commit_reference:
            raise subprocess.CalledProcessError(128, "git")

        return "abc123"

    with patch(
        "backend.batch_prediction_service.run_git_command",
        side_effect=validate_commit
    ), patch(
        "backend.batch_prediction_service.analyze_git_commit",
        side_effect=mock_commit_analysis
    ):

        result = predict_batch_commits(
            REPOSITORY_PATH,
            ["HEAD", "INVALID_COMMIT"]
        )

    assert result["status"] == "partial_success"
    assert result["total_commits"] == 2
    assert result["successful"] == 1
    assert result["failed"] == 1


def test_batch_prediction_all_commits_invalid():
    """A batch with no valid commits should return failed status."""

    with patch(
        "backend.batch_prediction_service.run_git_command",
        side_effect=subprocess.CalledProcessError(128, "git")
    ):

        result = predict_batch_commits(
            REPOSITORY_PATH,
            ["INVALID_1", "INVALID_2"]
        )

    assert result["status"] == "failed"
    assert result["successful"] == 0
    assert result["failed"] == 2


def test_batch_schema_rejects_duplicate_commits():
    """Duplicate commit references should be rejected."""

    with pytest.raises(ValidationError):

        BatchGitCommitRequest(
            repository_path=REPOSITORY_PATH,
            commit_hashes=["HEAD", "HEAD"]
        )
