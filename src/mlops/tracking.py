
from pathlib import Path

import mlflow

# Project root directory
ROOT = Path(__file__).resolve().parents[2]

# Local SQLite tracking database
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"

# Experiment name
HYBRID_EXPERIMENT = "CodePulse-Hybrid-XGBoost"

def configure_mlflow(experiment_name=HYBRID_EXPERIMENT):
    """
    Configure MLflow tracking and select an experiment.
    """

    mlflow.set_tracking_uri(TRACKING_URI)

    experiment = mlflow.set_experiment(experiment_name)

    return experiment