from pathlib import Path
import mlflow

from src.mlops.tracking import configure_mlflow


ROOT = Path(__file__).resolve().parents[1]


def main():
    configure_mlflow()

    report = (
        ROOT
        / "reports"
        / "hybrid_early_stopping"
        / "results.json"
    )

    if not report.exists():
        raise FileNotFoundError(
            f"Evaluation report not found: {report}"
        )

    with mlflow.start_run(
        run_name="mlflow-smoke-test"
    ):
        mlflow.log_param(
            "test",
            "tracking-verification"
        )

        mlflow.log_metric(
            "test_metric",
            1.0
        )

        mlflow.log_artifact(
            str(report),
            artifact_path="smoke_test"
        )

        run_id = mlflow.active_run().info.run_id

        print("Run ID:", run_id)

    print("MLflow smoke test completed successfully!")


if __name__ == "__main__":
    main()