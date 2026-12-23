"""Register v1.1.0 in the local MLflow Model Registry.  Run: python -m src.register_model"""
import json

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature

from .features import MODEL_VERSION, REGISTERED_NAME
from .train_v110 import OUT, ROOT, prepare


def main(tracking_uri=None):
    uri = tracking_uri or f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    meta = json.loads((OUT / "metadata.json").read_text())
    metrics = json.loads((OUT / "metrics.json").read_text())
    client = MlflowClient()

    try:  # do not create duplicates of the same file
        for v in client.search_model_versions(f"name='{REGISTERED_NAME}'"):
            v = client.get_model_version(REGISTERED_NAME, v.version)
            if v.tags.get("model_sha256") == meta["model_sha256"]:
                print(f"Already registered as version {v.version}")
                return v.version
    except mlflow.exceptions.MlflowException:
        pass

    name = "ames-real-estate-v1.1"
    if client.get_experiment_by_name(name) is None:
        client.create_experiment(name, artifact_location=(ROOT / "mlartifacts").as_uri())
    mlflow.set_experiment(name)

    model = joblib.load(OUT / "model.pkl")
    example = prepare(joblib.load(ROOT / "models" / "data_splits.pkl")["X_val"]).head(3)
    with mlflow.start_run(run_name=f"GB_v{MODEL_VERSION}"):
        mlflow.log_params({**meta["params"], "feature_count": len(meta["features"])})
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics["test"].items()})
        mlflow.log_artifact(str(OUT / "metadata.json"))
        mlflow.log_artifact(str(OUT / "metrics.json"))
        info = mlflow.sklearn.log_model(
            model, name="model", serialization_format="cloudpickle",
            signature=infer_signature(example, model.predict(example)),
            registered_model_name=REGISTERED_NAME)
    version = info.registered_model_version
    client.set_model_version_tag(REGISTERED_NAME, version, "semantic_version", MODEL_VERSION)
    client.set_model_version_tag(REGISTERED_NAME, version, "model_sha256", meta["model_sha256"])
    client.set_registered_model_alias(REGISTERED_NAME, "champion", version)
    print(f"Registered {REGISTERED_NAME} version {version} (v{MODEL_VERSION}), alias @champion")
    return version


if __name__ == "__main__":
    main()
