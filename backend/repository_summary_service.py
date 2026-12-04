
import logging

from src.git_extractor import run_git_command
from src.git_hybrid_pipeline import build_hybrid_feature_vector
from src.hybrid_explainer import predict_hybrid_commit


logger = logging.getLogger(__name__)


def predict_repository_summary(repository_path, max_commits=20):
    """
    Analyze recent commits and generate a repository-level risk summary.
    """

    # Step 1: Retrieve recent commit hashes.
    commit_output = run_git_command(
        repository_path,
        [
            "log",
            "-n",
            str(max_commits),
            "--format=%H"
        ]
    )

    commit_hashes = [
        commit.strip()
        for commit in commit_output.splitlines()
        if commit.strip()
    ]

    if not commit_hashes:
        raise ValueError("No commits found in the repository")

    results = []

    successful = 0
    failed = 0

    # Step 2: Predict risk for each commit.
    for commit_hash in commit_hashes:

        try:
            hybrid_features, _ = build_hybrid_feature_vector(
                repository_path,
                commit_hash
            )

            risk = float(
                predict_hybrid_commit(hybrid_features)
            )

            risk_percentage = round(risk * 100, 2)

            if risk >= 0.70:
                risk_level = "High"
            elif risk >= 0.40:
                risk_level = "Medium"
            else:
                risk_level = "Low"

            results.append({
                "commit": commit_hash,
                "predicted_bug_risk": risk,
                "risk_percentage": risk_percentage,
                "risk_level": risk_level,
                "status": "success"
            })

            successful += 1

        except Exception:
            logger.exception(
                "Failed to analyze commit %s",
                commit_hash
            )

            results.append({
                "commit": commit_hash,
                "status": "failed",
                "error": "Commit analysis failed"
            })

            failed += 1

    # Step 3: Calculate summary statistics.
    successful_results = [
        result for result in results
        if result["status"] == "success"
    ]

    if successful_results:
        average_risk = round(
            sum(
                result["risk_percentage"]
                for result in successful_results
            ) / len(successful_results),
            2
        )
    else:
        average_risk = None

    risk_distribution = {
        "high": sum(
            r["risk_level"] == "High"
            for r in successful_results
        ),
        "medium": sum(
            r["risk_level"] == "Medium"
            for r in successful_results
        ),
        "low": sum(
            r["risk_level"] == "Low"
            for r in successful_results
        )
    }

    # Step 4: Identify the five highest-risk commits.
    highest_risk_commits = sorted(
        successful_results,
        key=lambda result: result["predicted_bug_risk"],
        reverse=True
    )[:5]

    # Step 5: Determine overall processing status.
    if failed == 0:
        status = "success"
    elif successful == 0:
        status = "failed"
    else:
        status = "partial_success"

    return {
        "repository": repository_path,
        "total_commits_analyzed": len(commit_hashes),
        "average_risk_percentage": average_risk,
        "risk_distribution": risk_distribution,
        "highest_risk_commits": highest_risk_commits,
        "successful": successful,
        "failed": failed,
        "status": status
    }
