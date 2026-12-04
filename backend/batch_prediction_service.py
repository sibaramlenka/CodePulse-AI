
import subprocess
import logging

from src.git_extractor import run_git_command
from src.git_hybrid_pipeline import analyze_git_commit


logger = logging.getLogger(__name__)


def predict_batch_commits(repository_path, commit_hashes):
    """
    Validate and analyze multiple commits from one Git repository.

    A failure for one commit does not stop the remaining predictions.
    """

    results = []
    successful = 0
    failed = 0

    for commit_hash in commit_hashes:

        try:
            # Step 1: Resolve the reference to a valid commit SHA.
            resolved_hash = run_git_command(
                repository_path,
                [
                    "rev-parse",
                    "--verify",
                    "--end-of-options",
                    f"{commit_hash}^{{commit}}"
                ]
            ).strip()

            # Step 2: Analyze the validated commit.
            result = analyze_git_commit(
                repository_path=repository_path,
                commit_hash=resolved_hash
            )

            results.append({
                "commit": commit_hash,
                "resolved_commit": resolved_hash,
                "risk_percentage": result["risk_percentage"],
                "risk_level": result["risk_level"],
                "predicted_bug_risk": result["predicted_bug_risk"],
                "status": "success"
            })

            successful += 1

        except subprocess.CalledProcessError:
            results.append({
                "commit": commit_hash,
                "status": "failed",
                "error": "Invalid commit reference"
            })

            failed += 1

        except TimeoutError:
            results.append({
                "commit": commit_hash,
                "status": "failed",
                "error": "Git operation timed out"
            })

            failed += 1

        except OSError:
            results.append({
                "commit": commit_hash,
                "status": "failed",
                "error": "Unable to access the Git repository"
            })

            failed += 1

        except Exception:
            logger.exception(
                "Unexpected error while analyzing commit %s",
                commit_hash
            )

            results.append({
                "commit": commit_hash,
                "status": "failed",
                "error": "Unexpected error during commit analysis"
            })

            failed += 1

    # Step 3: Determine the overall batch status.
    if failed == 0:
        batch_status = "success"
    elif successful == 0:
        batch_status = "failed"
    else:
        batch_status = "partial_success"

    return {
        "status": batch_status,
        "total_commits": len(commit_hashes),
        "successful": successful,
        "failed": failed,
        "results": results
    }
