"""Generate notebooks/04_mlops_train_register_kaggle.ipynb (E2 retrain with MLflow + registry, runs on Kaggle GPU)."""
import nbformat as nbf

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = [
    md("# 04 · MLOps run: train RoBERTa (E2) with tracking and register the model\n"
       "Runs the same pipeline as `dvc.yaml` (fetch → prepare → train_e2) on a Kaggle GPU, logs to MLflow, registers "
       "`casie-event-detector`, and exports the model folder for the API.\n\n"
       "**Setup:** Settings → Accelerator **GPU**, Internet **On**. Add the code zip (`casie-mlops-code.zip`) as a Kaggle dataset "
       "(+ Add Input) and set `CODE_ZIP` below if its path differs. Takes about 10 minutes."),
    code("import glob, os, subprocess, sys\n"
         "CODE_ZIP = (glob.glob('/kaggle/input/**/casie-mlops-code.zip', recursive=True) or ['casie-mlops-code.zip'])[0]\n"
         "print('code zip:', CODE_ZIP)\n"
         "!rm -rf /kaggle/working/casie-mlops && mkdir -p /kaggle/working/casie-mlops\n"
         "!cd /kaggle/working/casie-mlops && unzip -q -o $CODE_ZIP\n"
         "os.chdir('/kaggle/working/casie-mlops')\n"
         "!pip install -q 'mlflow>=2.14' && pip list 2>/dev/null | grep -i -E '^(torch|transformers|datasets|accelerate|mlflow) '"),
    code("os.environ['PYTHONPATH'] = 'src'\n"
         "os.environ['MLFLOW_TRACKING_URI'] = 'sqlite:////kaggle/working/mlflow.db'\n"
         "# 1) data: pinned upstream commits, same as `dvc repro fetch prepare`\n"
         "!python scripts/fetch_raw.py --out data/raw --casie-commit 2c8beef56d48e8de6599891c6a5e0e5f0d82e20c --textee-commit 567baa9bf8461daf9d53c8afc5bbf3938b365dd3\n"
         "!python scripts/prepare_data.py --casie data/raw/CASIE/data/annotation --textee data/raw/TextEE/data/preprocessing/casie --out data/processed | tail -5"),
    code("# 2) record the earlier Colab/Kaggle runs in the same MLflow store (imported), then train E2 with live tracking\n"
         "!python scripts/import_existing_runs.py --adapter none 2>&1 | tail -3\n"
         "!python -m eventdet.train_encoder --model FacebookAI/roberta-base --data data/processed --out runs/E2 "
         "--seed 13 --epochs 8 --lr 3e-5 --bs 16 --eval_test --mlflow --experiment casie-event-detection "
         "--run_name E2_s13_live --register_as casie-event-detector 2>&1 | grep -v -i 'warn' | tail -15"),
    code("# 3) export: model folder for the API + a readable MLflow summary\n"
         "!python scripts/export_model.py --name casie-event-detector --alias candidate --out models/casie-event-detector\n"
         "!python scripts/export_mlflow_summary.py | tail -25\n"
         "!ls -la models/casie-event-detector"),
    code("# 4) sanity check the exported model through the real API code (no server needed)\n"
         "import sys; sys.path.insert(0, 'src')\n"
         "from eventdet import serve\n"
         "assert serve.load_model('models/casie-event-detector')\n"
         "text = 'Attackers exploited a vulnerability to steal data from 5 million customers. The vendor released a patch on Monday.'\n"
         "for e in serve.run(text): print(e)"),
    code("# 5) bundle the outputs to download (Output tab -> download), then give them to whoever finishes the repo\n"
         "!cd /kaggle/working && zip -qr mlops_outputs.zip casie-mlops/models casie-mlops/runs/E2/results.json "
         "casie-mlops/reports/mlflow_summary.md mlflow.db mlruns && ls -la mlops_outputs.zip"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
nbf.write(nb, "notebooks/04_mlops_train_register_kaggle.ipynb")
print("wrote notebook")
