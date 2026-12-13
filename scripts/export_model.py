"""Download the registered model from MLflow into a plain folder for the API/Docker image.
python scripts/export_model.py --name casie-event-detector --alias candidate --out models/casie-event-detector"""
import argparse, os, shutil, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from eventdet.tracking import _mlflow

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="casie-event-detector"); ap.add_argument("--alias", default="candidate")
ap.add_argument("--out", default="models/casie-event-detector")
a = ap.parse_args()
mlflow = _mlflow(); c = mlflow.MlflowClient()
mv = c.get_model_version_by_alias(a.name, a.alias)
local = mlflow.artifacts.download_artifacts(mv.source)
shutil.rmtree(a.out, ignore_errors=True); shutil.copytree(local, a.out)
print("exported", a.name, "v" + str(mv.version), "->", a.out)
