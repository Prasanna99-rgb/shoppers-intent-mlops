import os
import sys

import mlflow
import mlflow.sklearn
from dotenv import load_dotenv

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.logger import get_logger

load_dotenv()

logger = get_logger(__name__)


def init_mlflow():
    """
    Initialize MLflow tracking.
    """
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "./mlruns")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("shoppers_intent_classification")

    logger.info("MLflow initialized successfully.")


def log_single_run(model, model_name, metrics, is_best=False):
    """
    Log one trained model to MLflow.

    Parameters
    ----------
    model : trained sklearn model
    model_name : str
    metrics : dict
    is_best : bool
    """

    with mlflow.start_run(run_name=model_name):

        # -------------------------
        # Parameters
        # -------------------------
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("is_best_model", is_best)

        if hasattr(model, "n_estimators"):
            mlflow.log_param("n_estimators", model.n_estimators)

        if hasattr(model, "max_depth"):
            mlflow.log_param("max_depth", model.max_depth)

        # -------------------------
        # Metrics
        # -------------------------
        for metric_name, value in metrics.items():
            mlflow.log_metric(metric_name, float(value))

        # -------------------------
        # Save model
        # -------------------------
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path=model_name
        )

        logger.info(f"{model_name} logged successfully.")

        # -------------------------
        # Register Best Model
        # -------------------------
        if is_best:

            run_id = mlflow.active_run().info.run_id

            model_uri = f"runs:/{run_id}/{model_name}"

            try:
                mlflow.register_model(
                    model_uri=model_uri,
                    name="shoppers_intent_best_model"
                )

                logger.info(
                    f"{model_name} registered as Best Model."
                )

            except Exception as e:
                logger.warning(
                    f"Model Registry skipped: {e}"
                )


def log_all_runs(models, best_model_name):
    """
    Log every trained model.

    Parameters
    ----------
    models : dict

    Example:

    {
        "RandomForest": (rf_model, rf_metrics),
        "XGBoost": (xgb_model, xgb_metrics),
        "LightGBM": (lgb_model, lgb_metrics)
    }

    best_model_name : str
    """

    init_mlflow()

    for model_name, (model, metrics) in models.items():

        log_single_run(
            model=model,
            model_name=model_name,
            metrics=metrics,
            is_best=(model_name == best_model_name)
        )

    logger.info("All experiments logged successfully.")


def log_final_model(
    model,
    model_name,
    params,
    metrics,
    ):
    """
    Log final tuned model to MLflow.
    """

    init_mlflow()

    with mlflow.start_run(run_name=f"Final_{model_name}"):

        # Log hyperparameters
        mlflow.log_params(params)

        # Log metrics
        mlflow.log_metrics(metrics)

        # Save model
        mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="final_model"
)

        # Log additional artifacts
        artifacts = [
           "artifacts/model_evaluation.png",
           "artifacts/feature_importance.png",
           "models/final_model_metadata.json",
    ]

        for artifact in artifacts:
            if os.path.exists(artifact):
                 mlflow.log_artifact(artifact)

        logger.info(f"Final tuned model ({model_name}) logged successfully.")