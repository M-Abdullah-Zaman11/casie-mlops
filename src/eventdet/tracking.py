"""Thin MLflow helpers shared by training and the import scripts.

Tracking store defaults to a local SQLite file (needed for the Model Registry):
  MLFLOW_TRACKING_URI=sqlite:///mlflow.db   (override to use a remote server)
"""
import os


def _mlflow():
    import mlflow
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    return mlflow


def flatten_scores(s, prefix):
    """Reduce a scorer result (core.score) to flat numeric MLflow metrics."""
    m = {}
    for key in ("trigger_cls", "trigger_id", "overlap_cls"):
        for k in ("precision", "recall", "f1"):
            m[f"{prefix}_{key}_{k}"] = float(s[key][k])
    m[f"{prefix}_macro_f1"] = float(s["macro_f1"])
    for t, v in s.get("per_type", {}).items():
        m[f"{prefix}_f1_{t.replace('.', '_')}"] = float(v["f1"])
    m[f"{prefix}_n_ungrounded_or_invalid"] = float(s.get("n_ungrounded_or_invalid", 0))
    return m


def start_run(experiment, run_name, params=None, tags=None):
    mlflow = _mlflow()
    mlflow.set_experiment(experiment)
    run = mlflow.start_run(run_name=run_name, tags=tags or {})
    if params:
        mlflow.log_params({k: str(v) for k, v in params.items()})
    return mlflow, run


def register(mlflow, run_id, artifact_path, name, alias=None, tags=None):
    """Register the artifact folder runs:/<run_id>/<artifact_path> as a new version of model `name`.

    Uses the client API (not mlflow.register_model) because our artifacts are plain Hugging Face /
    PEFT folders, not MLflow-flavored models."""
    client = mlflow.MlflowClient()
    try:
        client.create_registered_model(name)
    except mlflow.exceptions.MlflowException:
        pass  # already exists
    run = client.get_run(run_id)
    mv = client.create_model_version(name, source=f"{run.info.artifact_uri}/{artifact_path}", run_id=run_id)
    for k, v in (tags or {}).items():
        client.set_model_version_tag(name, mv.version, k, v)
    if alias:
        client.set_registered_model_alias(name, alias, mv.version)
    return mv
