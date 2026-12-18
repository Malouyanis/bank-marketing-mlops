import json
import shutil
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from mlops_projet.models.train import MODEL_NAME

DOSSIER = Path("modele")


def main() -> None:
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = MlflowClient()
    version = client.get_model_version_by_alias(MODEL_NAME, "champion")
    run = client.get_run(version.run_id)

    shutil.rmtree(DOSSIER, ignore_errors=True)
    mlflow.artifacts.download_artifacts(f"models:/{MODEL_NAME}@champion", dst_path=str(DOSSIER))
    info = {
        "nom": MODEL_NAME,
        "version": version.version,
        "modele": run.data.params.get("model", "hgb"),
        "seuil": float(run.data.params.get("seuil", 0.1)),
        "run_id": version.run_id,
    }
    (DOSSIER / "info.json").write_text(json.dumps(info, indent=2))
    print(
        f"@champion exporté dans {DOSSIER}/ : version {info['version']}, "
        f"{info['modele']}, seuil {info['seuil']}"
    )


if __name__ == "__main__":
    main()
