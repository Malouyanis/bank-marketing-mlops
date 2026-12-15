"""Choisit le champion et le challenger parmi les modèles inscrits au registre."""

import mlflow
from mlflow import MlflowClient

from mlops_projet.models.train import MODEL_NAME


def main() -> None:
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = MlflowClient()
    runs = mlflow.search_runs(
        experiment_names=["bank-marketing"],
        filter_string="tags.candidat = 'True'",
        order_by=["metrics.cout_val ASC", "attributes.start_time ASC"],
    )
    champion = runs.iloc[0]
    autres = runs[runs["params.model"] != champion["params.model"]]
    challenger = autres.iloc[0]
    for alias, run in [("champion", champion), ("challenger", challenger)]:
        version = client.search_model_versions(f"run_id = '{run.run_id}'")[0].version
        client.set_registered_model_alias(MODEL_NAME, alias, version)
        print(
            f"@{alias} : version {version}, {run['params.model']} "
            f"({run['metrics.cout_val']:.0f} €)"
        )


if __name__ == "__main__":
    main()
