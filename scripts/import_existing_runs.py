"""Import the runs we already completed on Colab/Kaggle into MLflow (clearly tagged source=imported),
and register the B2 LoRA adapter in the Model Registry.

Why: those runs happened before the MLOps layer existed. Their params, per-epoch curves, scores and
artifacts are read from results/ so nothing is re-trained or re-typed. New runs use `--mlflow` directly.

python scripts/import_existing_runs.py [--adapter results/slm/runs/B2/epoch1]
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from eventdet import tracking

EXP = "casie-event-detection"


def jl(p):
    return json.load(open(p, encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--adapter", default="results/slm/runs/B2/epoch1")
    a = ap.parse_args()
    R = a.results
    n = 0

    # E0 lexicon baseline
    e0 = jl(f"{R}/E0_lexicon.json")
    mlf, run = tracking.start_run(EXP, "E0_lexicon", {"model": "lexicon", "threshold": e0["threshold"]},
                                  {"track": "baseline", "source": "imported", "ran_on": "local"})
    for part in ("dev", "test"):
        mlf.log_metrics(tracking.flatten_scores(e0[part], part))
    mlf.log_artifact(f"{R}/E0_lexicon.json"); mlf.end_run(); n += 1

    # E1 / E2, three seeds each (Colab)
    for p in sorted(glob.glob(f"{R}/encoder/runs/*/results.json")):
        name = os.path.basename(os.path.dirname(p)); r = jl(p)
        mlf, run = tracking.start_run(EXP, name, {k: v for k, v in r["config"].items() if k != "out"},
                                      {"track": "encoder", "source": "imported", "ran_on": "Colab"})
        for ep in r["epochs"]:
            mlf.log_metrics({"dev_f1": ep["dev_f1"], "dev_id_f1": ep["dev_id_f1"],
                             **({"train_loss": ep["train_loss"]} if ep["train_loss"] is not None else {})}, step=ep["epoch"])
        for part in ("dev", "test"):
            if part in r:
                mlf.log_metrics(tracking.flatten_scores(r[part], part))
        mlf.log_metrics({"train_seconds": r["train_seconds"], "n_parameters": r["params"]})
        mlf.log_artifact(p); mlf.end_run(); n += 1

    # Qwen runs (Kaggle): B0 zero-shot, B1 3-shot, B2 fine-tuned (1 epoch)
    for rid, label in (("B0", "zero-shot"), ("B1", "3-shot"), ("B2_e1", "LoRA 1 epoch")):
        for part in ("dev", "test"):
            p = f"{R}/slm/runs/{rid}/{part}_results.json"
            if not os.path.exists(p):
                continue
            r = jl(p); c = r["config"]
            params = {"model": "Qwen2.5-1.5B-Instruct", "variant": label, "part": part, "max_new": c.get("max_new"),
                      "lora_r": c.get("r") if rid == "B2_e1" else "none"}
            mlf, run = tracking.start_run(EXP, f"{rid}_{part}", params,
                                          {"track": "slm", "source": "imported", "ran_on": "Kaggle"})
            mlf.log_metrics(tracking.flatten_scores(r["scores"], part))
            mlf.log_metric("sec_per_segment", r["sec_per_segment"])
            for k, v in r["stats"].items():
                if isinstance(v, (int, float)):
                    mlf.log_metric(f"gen_{k}", v)
            mlf.log_artifact(p); mlf.end_run(); n += 1

    # Model registry: the trained LoRA adapter weights (B2)
    if os.path.isdir(a.adapter):
        mlf, run = tracking.start_run(EXP, "B2_lora_adapter",
                                      {"base_model": "Qwen/Qwen2.5-1.5B-Instruct", "lora_r": 16, "lora_alpha": 32, "epochs": 1},
                                      {"track": "slm", "source": "imported", "ran_on": "Kaggle"})
        mlf.log_artifacts(a.adapter, artifact_path="adapter")
        mv = tracking.register(mlf, run.info.run_id, "adapter", "casie-qwen-lora-adapter", alias="candidate",
                               tags={"test_f1": "0.2396", "base_model": "Qwen2.5-1.5B-Instruct"})
        print("registered casie-qwen-lora-adapter version", mv.version)
        mlf.end_run()
    else:
        print("adapter folder not found, skipping registry:", a.adapter)
    print("imported runs:", n)


if __name__ == "__main__":
    main()
