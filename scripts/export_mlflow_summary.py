"""Write a readable snapshot of the MLflow store (runs + registry) to reports/mlflow_summary.md.
Committed to git so reviewers can see the experiment records without running a server.
python scripts/export_mlflow_summary.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from eventdet.tracking import _mlflow

mlflow = _mlflow(); client = mlflow.MlflowClient()
exp = client.get_experiment_by_name("casie-event-detection")
runs = client.search_runs([exp.experiment_id], order_by=["tags.mlflow.runName ASC"], max_results=500)
L = ["# MLflow snapshot", "", f"Tracking store: `{mlflow.get_tracking_uri()}` · experiment `{exp.name}` · {len(runs)} runs", "",
     "Primary metric: exact span + type F1 (`*_trigger_cls_f1`). `source=imported` runs were completed on Colab/Kaggle before the",
     "MLOps layer existed and were imported from `results/`; `source=live` runs are logged directly by `train_encoder --mlflow`.", "",
     "| Run | Track | Source | Dev F1 | Test F1 | Test precision | Test recall |", "|---|---|---|---|---|---|---|"]
f = lambda m, k: f"{m[k]:.3f}" if k in m else "-"
for r in runs:
    m = r.data.metrics
    L.append(f"| {r.data.tags.get('mlflow.runName')} | {r.data.tags.get('track','')} | {r.data.tags.get('source','')} | "
             f"{f(m,'dev_trigger_cls_f1')} | {f(m,'test_trigger_cls_f1')} | {f(m,'test_trigger_cls_precision')} | {f(m,'test_trigger_cls_recall')} |")
L += ["", "## Model registry", "", "| Model | Version | Alias | Source run | Tags |", "|---|---|---|---|---|"]
for rm in client.search_registered_models():
    for mv in client.search_model_versions(f"name='{rm.name}'"):
        al = ",".join(k for k, v in rm.aliases.items() if str(v) == str(mv.version))
        L.append(f"| {rm.name} | {mv.version} | {al} | `{mv.run_id[:8]}` | {dict(mv.tags)} |")
os.makedirs("reports", exist_ok=True)
open("reports/mlflow_summary.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
