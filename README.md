# CASIE: cybersecurity event detection, from NLP project to MLOps pipeline

**Muhammad Abdullah**

This repository holds two connected pieces of work:

1. **NLP course project:** *Cybersecurity News Event Detection and Classification Using Fine-Tuned Language Models*. A dataset audit, seven models (keyword baseline, DistilBERT, RoBERTa, and Qwen2.5-1.5B zero-shot, 3-shot and LoRA), and the written report and paper.
2. **MLOps course project (Phase 1 and 2):** the same work made repeatable and deployable: DVC data versioning, a pipeline, MLflow tracking, a model registry, a FastAPI service, Docker, Compose and CI/CD.

## Repository map

| Folder or file | What is in it |
|---|---|
| `src/eventdet/` | The code: data and scoring (`core.py`), lexicon baseline, encoder training (`train_encoder.py`), Qwen runs (`slm.py`), MLflow helpers (`tracking.py`), the API (`serve.py`) |
| `scripts/` | Dataset audit and preparation, running baselines, analysis, figures, MLflow import/export, model export, API scoring |
| `notebooks/` | 01 encoders (Colab), 02 and 03 Qwen (Colab, Kaggle), 04 MLOps training run with tracking (Kaggle). Saved without outputs. |
| `reports/` | Final report, dataset audit, results log, IEEE paper PDF, audit evidence in `reports/audit/` |
| `paper/` | IEEE paper LaTeX source, bibliography and figures |
| `results/` | Scores and predictions for every model and seed (JSON), error analysis, served-path evaluation |
| `dvc.yaml`, `params.yaml`, `dvc.lock` | The reproducible pipeline and its settings |
| `Dockerfile`, `docker-compose.yml`, `.github/workflows/` | Deployment and CI/CD |
| `docs/` | Architecture diagram |
| `tests/` | Automatic tests for the data, scorer and API |

**What is not in git (by design):** the dataset text, trained model weights, and the MLflow database. The README below explains how to rebuild or regenerate each one.

**Task:** find the word(s) in a cybersecurity news article that signal an event (ransomware, data breach, phishing, vulnerability discovered/patched) and label the event type. Scored by exact span + type F1.

| Model | What it is | Test F1 |
|---|---|---|
| E0 | keyword lexicon baseline | 0.484 |
| E1 | DistilBERT fine-tuned | 0.601 |
| **E2** | **RoBERTa-base fine-tuned (model to be served)** | **0.659** |
| B0 / B1 | Qwen2.5-1.5B zero-shot / 3-shot | 0.025 / 0.016 |
| B2 | Qwen2.5-1.5B + LoRA | 0.240 |

Full analysis: `reports/final_report.md`, `reports/dataset_audit.md`.

## Phase 1: what is in this repo

| Requirement | Where |
|---|---|
| Data versioning (DVC) | `data/raw` and `data/processed` are DVC outputs; `dvc.lock` pins hashes; remote configured in `.dvc/config` |
| Pipeline | `dvc.yaml`: `fetch → prepare → lexicon_e0`, `prepare → train_e1`, `prepare → train_e2`. Parameters in `params.yaml` |
| Experiment tracking (MLflow) | `src/eventdet/tracking.py`, `train_encoder.py --mlflow`. Snapshot of all runs: run `python scripts/export_mlflow_summary.py` to write `reports/mlflow_summary.md` |
| Model registry | `casie-event-detector` (RoBERTa, E2) is registered by the `train_e2` stage. The Qwen LoRA adapter can be registered with `python scripts/import_existing_runs.py --adapter <adapter folder>` when the adapter files are available. |
| Tests | `tests/` (`python -m pytest`) |

Run evidence: the 11 earlier Colab/Kaggle runs were imported into MLflow (tagged `source=imported`). RoBERTa was then retrained live on an RTX A4000 (`E2_s13_live`, tagged `source=live`, 8 epochs, about 2.4 minutes): dev F1 0.630, **test F1 0.665**, registered as `casie-event-detector` v1. The headline number stays the 3-seed mean (0.654 ± 0.004); the live run is a fourth, independent run.

## Reproduce

```bash
pip install -r requirements.txt
dvc remote list                      # remote is ../cyber-dvc-storage (any folder works)
dvc repro fetch prepare              # downloads pinned CASIE + TextEE commits, rebuilds data (byte-identical to ours)
dvc repro lexicon_e0                 # CPU, seconds
dvc repro train_e2                   # GPU recommended; logs to MLflow and registers the model
dvc push                             # copy data/models to the DVC remote
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Import our earlier runs and re-create the summary:
`python scripts/import_existing_runs.py && python scripts/export_mlflow_summary.py`

### Run training on Kaggle (GPU, internet on)
Open `notebooks/04_mlops_train_register_kaggle.ipynb` on Kaggle, add the zipped code as an input dataset, and run all cells.
It rebuilds the data, trains RoBERTa (about 2 minutes on a GPU) with MLflow tracking, registers `casie-event-detector`,
exports `models/casie-event-detector` for the API, and zips everything for download.

## Phase 2: serving, containers, CI/CD

![architecture](docs/architecture.png)

| Requirement | Where |
|---|---|
| Architecture diagram | `docs/architecture.svg` / `.png` (above) |
| Inference server (FastAPI) | `src/eventdet/serve.py`: `POST /predict` (text → events), `GET /health` |
| Dockerfile | `Dockerfile` (CPU-only torch, model mounted not baked in) |
| Docker Compose | `docker-compose.yml`: `api` (:8000) + `mlflow` (:5000) |
| CI/CD | `.github/workflows/ci.yml` (tests + lint + docker build on every push), `cd.yml` (build and push image to GHCR on a `v*` tag) |
| Tests | `tests/test_api.py` (health, 503 without model, response shape, validation) |

```bash
python scripts/export_model.py          # registry -> models/casie-event-detector (after train_e2)
docker compose up --build
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"text":"Hackers breached the company and stole customer data."}'
```

Verified on a Windows PC with an RTX A4000 and Docker Desktop:
- The model was exported from the MLflow registry (`scripts/export_model.py`) and served with FastAPI.
- Scoring the **serving path** on the full test set (`scripts/eval_served.py`, regex word split, one request per segment) gives test F1 **0.6655**, the same as the training-time evaluation (0.665), so the simpler word splitter costs nothing measurable. Details in `results/served_eval.json`.
- `docker build` succeeds and `docker compose up` starts both services; the API container reports healthy and `/predict` returns correct events from inside the container.

Not verified: the GitHub Actions workflows have not run yet (they need the repository pushed to GitHub), and there is no live public endpoint.

## Troubleshooting
- With `transformers` 5.x, training could crash mid-run with a Hugging Face "429 Too Many Requests" error from the optional hub-kernels feature. The code now sets `USE_HUB_KERNELS=0` by default.

## Data and licence notes
- The CASIE dataset has no explicit licence, so its article text is **not** included here. `scripts/fetch_raw.py` downloads it from the upstream repositories at pinned commits. `reports/audit/` contains short text excerpts used as evidence in the dataset audit; remove that folder if you prefer to publish no excerpts.
- Our own code is under the MIT licence (see `LICENSE`). The dataset and the upstream TextEE splits keep their own terms.
- The trained model weights are not committed (large files). Rebuild them with notebook 04 or `dvc repro train_e2`.

## Notes
- CASIE has no explicit license, so article text is not published here; it is fetched from the upstream repo at a pinned commit.
- Serving choice for Phase 2: E2 (124M parameters, CPU-capable) rather than Qwen (GPU, F1 0.24).
