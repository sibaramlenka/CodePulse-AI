
import requests

from frontend.config import API_BASE_URL


def handle_api_error(error):
    """Extract a meaningful error message from an API exception."""

    if isinstance(error, requests.exceptions.HTTPError):
        response = error.response

        if response is not None:
            try:
                error_data = response.json()

                # FastAPI commonly returns errors in the "detail" field.
                detail = error_data.get(
                    "detail",
                    error_data.get("message", "An unexpected API error occurred.")
                )

                # Handle Pydantic validation error lists.
                if isinstance(detail, list):
                    messages = [
                        item.get("msg", str(item))
                        if isinstance(item, dict)
                        else str(item)
                        for item in detail
                    ]
                    detail = "; ".join(messages)

                return {
                    "status": "error",
                    "status_code": response.status_code,
                    "message": str(detail)
                }

            except ValueError:
                pass

        return {
            "status": "error",
            "message": "The server returned an HTTP error."
        }

    if isinstance(error, requests.exceptions.Timeout):
        return {
            "status": "error",
            "message": "The request timed out. Please try again."
        }

    if isinstance(error, requests.exceptions.ConnectionError):
        return {
            "status": "error",
            "message": "Cannot connect to the backend. Make sure FastAPI is running."
        }

    return {
        "status": "error",
        "message": "An unexpected communication error occurred."
    }


def check_backend_health():
    """Check whether the FastAPI backend is running."""

    try:
        response = requests.get(
            f"{API_BASE_URL}/health",
            timeout=5
        )
        response.raise_for_status()
        return response.json()

    except requests.exceptions.RequestException as error:
        return handle_api_error(error)


def get_model_info():
    """Retrieve model information from the backend."""

    try:
        response = requests.get(
            f"{API_BASE_URL}/model-info",
            timeout=10
        )
        response.raise_for_status()
        return response.json()

    except requests.exceptions.RequestException as error:
        return handle_api_error(error)


def predict_git_commit(repository_path, commit_hash="HEAD"):
    """Request bug-risk prediction for a Git commit."""

    try:
        response = requests.post(
            f"{API_BASE_URL}/predict-git",
            json={
                "repository_path": repository_path,
                "commit_hash": commit_hash
            },
            timeout=180
        )
        response.raise_for_status()
        return response.json()

    except requests.exceptions.RequestException as error:
        return handle_api_error(error)


def get_repository_summary(repository_path, max_commits=20):
    """Retrieve repository-level risk analytics."""

    try:
        response = requests.post(
            f"{API_BASE_URL}/repository-summary",
            json={
                "repository_path": repository_path,
                "max_commits": max_commits
            },
            timeout=600
        )
        response.raise_for_status()
        return response.json()

    except requests.exceptions.RequestException as error:
        return handle_api_error(error)


def predict_batch_commits(repository_path, commit_hashes):
    """Request bug-risk predictions for multiple Git commits."""

    try:
        response = requests.post(
            f"{API_BASE_URL}/predict-batch",
            json={
                "repository_path": repository_path,
                "commit_hashes": commit_hashes
            },
            timeout=600
        )
        response.raise_for_status()
        return response.json()

    except requests.exceptions.RequestException as error:
        return handle_api_error(error)
