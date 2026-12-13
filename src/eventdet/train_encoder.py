"""E1/E2: encoder token classification (11-tag BIO over TextEE words), Hugging Face Trainer.

Long segments are split into overlapping subword windows (max_len, stride). Labels go on the
first subtoken of each word (-100 elsewhere). At inference each word takes the prediction from
the window where it is farthest from a window edge. Model selection: dev trigger_cls F1 per epoch.

python -m eventdet.train_encoder --model distilbert/distilbert-base-cased --data data/processed --out runs/E1 --seed 13
Add --eval_test only for the final, already-selected configuration.
"""
import os
# transformers>=5 tries to fetch optional hub kernels mid-training (can hit HF rate limits); we do not need them
os.environ.setdefault("USE_HUB_KERNELS", "0")
import argparse, json, time
import numpy as np, torch
from transformers import (AutoTokenizer, AutoModelForTokenClassification, DataCollatorForTokenClassification,
                          Trainer, TrainingArguments, TrainerCallback, set_seed)
from datasets import Dataset
from eventdet.core import TAGS, TAG2ID, events_to_word_tags, word_tags_to_events, score


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def windows(tok, recs, max_len, stride, with_labels):
    """Return list of feature dicts, each with rec index and word_ids for decoding."""
    feats = []
    for ri, r in enumerate(recs):
        words = [r["text"][s:e] for s, e in r["words"]]
        tags = events_to_word_tags(r["words"], r["events"]) if with_labels else None
        enc = tok(words, is_split_into_words=True, truncation=True, max_length=max_len, stride=stride,
                  return_overflowing_tokens=True)
        for k in range(len(enc["input_ids"])):
            wids = enc.word_ids(k)
            f = {"input_ids": enc["input_ids"][k], "attention_mask": enc["attention_mask"][k], "rec": ri, "word_ids": wids}
            if with_labels:
                lab, prev = [], None
                for w in wids:
                    lab.append(-100 if w is None or w == prev else TAG2ID[tags[w]])
                    prev = w
                f["labels"] = lab
            feats.append(f)
    return feats


def decode(recs, feats, logits_list):
    """Merge window predictions back to word-level tags, then to char-span events."""
    best = [dict() for _ in recs]  # rec -> word -> (centrality, tag_id)
    for f, lg in zip(feats, logits_list):
        wids = f["word_ids"]
        pos = [i for i, w in enumerate(wids) if w is not None]
        lo, hi = pos[0], pos[-1]
        prev = None
        for i, w in enumerate(wids):
            if w is None or w == prev:
                prev = w if w is not None else prev
                continue
            prev = w
            c = min(i - lo, hi - i)
            if w not in best[f["rec"]] or c > best[f["rec"]][w][0]:
                best[f["rec"]][w] = (c, int(np.argmax(lg[i])))
    preds = {}
    for ri, r in enumerate(recs):
        tags = [TAGS[best[ri].get(w, (0, 0))[1]] for w in range(len(r["words"]))]
        preds[r["wnd_id"]] = word_tags_to_events(r["words"], tags, r["text"])
    return preds


def predict(trainer, recs, feats):
    ds = Dataset.from_list([{k: f[k] for k in ("input_ids", "attention_mask")} for f in feats])
    out = trainer.predict(ds)
    lg = out.predictions
    return decode(recs, feats, [lg[i][:len(f["input_ids"])] for i, f in enumerate(feats)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilbert/distilbert-base-cased")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--eval_test", action="store_true")
    ap.add_argument("--mlflow", action="store_true", help="log params/metrics/model to MLflow")
    ap.add_argument("--experiment", default="casie-event-detection")
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--register_as", default=None, help="register the best model under this registry name")
    a = ap.parse_args()
    set_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    tr, dv, te = (load(os.path.join(a.data, f"{p}.jsonl")) for p in ("train", "dev", "test"))
    tok = AutoTokenizer.from_pretrained(a.model, **({"add_prefix_space": True} if "roberta" in a.model.lower() else {}))
    max_len = min(a.max_len, tok.model_max_length)
    ftr = windows(tok, tr, max_len, a.stride, True)
    fdv = windows(tok, dv, max_len, a.stride, False)
    print(f"windows: train {len(ftr)} (segments {len(tr)}), dev {len(fdv)} (segments {len(dv)})")
    model = AutoModelForTokenClassification.from_pretrained(
        a.model, num_labels=len(TAGS), id2label=dict(enumerate(TAGS)), label2id=TAG2ID, ignore_mismatched_sizes=True)
    ds_tr = Dataset.from_list([{k: f[k] for k in ("input_ids", "attention_mask", "labels")} for f in ftr])
    args = TrainingArguments(output_dir=os.path.join(a.out, "ckpt"), per_device_train_batch_size=a.bs,
                             per_device_eval_batch_size=32, learning_rate=a.lr, num_train_epochs=a.epochs,
                             warmup_steps=int(0.1 * a.epochs * -(-len(ftr) // a.bs)), weight_decay=0.01, lr_scheduler_type="linear",
                             save_strategy="no", logging_steps=20, report_to=[], seed=a.seed,
                             fp16=torch.cuda.is_available())
    log = {"config": vars(a), "epochs": []}
    mlf = None
    if a.mlflow:
        from eventdet import tracking
        mlf, run = tracking.start_run(a.experiment, a.run_name or os.path.basename(a.out.rstrip("/")),
                                      params={k: v for k, v in vars(a).items() if k not in ("mlflow", "register_as")},
                                      tags={"track": "encoder", "source": "live"})

    trainer = Trainer(model=model, args=args, train_dataset=ds_tr,
                      data_collator=DataCollatorForTokenClassification(tok))

    class DevEval(TrainerCallback):
        best = -1.0

        def on_epoch_end(self, args_, state, control, **kw):
            s = score(dv, predict(trainer, dv, fdv))
            ep = {"epoch": round(state.epoch), "dev_f1": s["trigger_cls"]["f1"], "dev_id_f1": s["trigger_id"]["f1"],
                  "train_loss": next((h["loss"] for h in reversed(state.log_history) if "loss" in h), None)}
            log["epochs"].append(ep)
            print(ep)
            if mlf:
                mlf.log_metrics({"dev_f1": ep["dev_f1"], "dev_id_f1": ep["dev_id_f1"],
                                 **({"train_loss": ep["train_loss"]} if ep["train_loss"] is not None else {})}, step=ep["epoch"])
            if ep["dev_f1"] > self.best:
                self.best = ep["dev_f1"]
                trainer.save_model(os.path.join(a.out, "best"))
                tok.save_pretrained(os.path.join(a.out, "best"))

    trainer.add_callback(DevEval())
    t0 = time.time()
    trainer.train()
    log["train_seconds"] = round(time.time() - t0, 1)

    # reload best checkpoint and evaluate
    trainer.model = AutoModelForTokenClassification.from_pretrained(os.path.join(a.out, "best")).to(trainer.args.device)
    parts = [("dev", dv, fdv)]
    if a.eval_test:
        parts.append(("test", te, windows(tok, te, max_len, a.stride, False)))
    for name, recs, feats in parts:
        t0 = time.time()
        preds = predict(trainer, recs, feats)
        log[f"{name}_infer_seconds"] = round(time.time() - t0, 2)
        log[name] = score(recs, preds)
        json.dump(preds, open(os.path.join(a.out, f"{name}_preds.json"), "w"))
    log["params"] = sum(p.numel() for p in trainer.model.parameters())
    json.dump(log, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    if mlf:
        from eventdet import tracking
        for name, *_ in parts:
            mlf.log_metrics(tracking.flatten_scores(log[name], name))
        mlf.log_metric("train_seconds", log["train_seconds"])
        mlf.log_metric("n_parameters", log["params"])
        mlf.log_artifact(os.path.join(a.out, "results.json"))
        mlf.log_artifacts(os.path.join(a.out, "best"), artifact_path="model")
        if a.register_as:
            mv = tracking.register(mlf, run.info.run_id, "model", a.register_as, alias="candidate",
                                   tags={"dev_f1": f"{max(e['dev_f1'] for e in log['epochs']):.4f}"})
            print("registered", a.register_as, "version", mv.version)
        mlf.end_run()
    for name, *_ in parts:
        s = log[name]
        print(name, "trigger_cls F1 %.4f  trigger_id F1 %.4f  macro %.4f  overlap %.4f" %
              (s["trigger_cls"]["f1"], s["trigger_id"]["f1"], s["macro_f1"], s["overlap_cls"]["f1"]))


if __name__ == "__main__":
    main()
