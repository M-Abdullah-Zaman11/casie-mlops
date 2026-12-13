"""Track B: Qwen2.5-1.5B-Instruct base vs LoRA fine-tuned, identical prompt/schema/decoding/parser/scorer.

  B0 zero-shot base:   python -m eventdet.slm eval --mode zero --part dev --out runs/B0
  B1 few-shot base:    python -m eventdet.slm eval --mode few  --part dev --out runs/B1
  B2 fine-tune:        python -m eventdet.slm train --out runs/B2
                       python -m eventdet.slm eval --mode zero --adapter runs/B2/epoch2 --part dev --out runs/B2_e2

The model outputs a JSON list of {"type","trigger"} in text order; code grounds each trigger to an exact
character span (core.ground). Unparseable outputs, invalid types and ungrounded triggers are counted;
invalid/ungrounded predictions are scored as false positives.
"""
import argparse, json, os, re, time, collections as C
from eventdet.core import LABELS, ground, score

MODEL = os.environ.get("SLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
SYSTEM = """You are an information-extraction system for cybersecurity news. Find every mention of these five event types and its trigger:
- Attack.Databreach: an attacker compromises, steals, leaks or exposes data (e.g. "stole", "data breach", "exposed").
- Attack.Phishing: deceiving people via fake messages or impersonation to obtain data or money (e.g. "phishing", "posing as", "trick").
- Attack.Ransom: ransomware or extortion demanding payment (e.g. "ransomware attack", "pay the ransom", "demanded").
- Discover.Vulnerability: a security flaw is found, disclosed, reported or exploited (e.g. "discovered", "disclosed", "be exploited").
- Patch.Vulnerability: a fix or update for a vulnerability is released or applied (e.g. "patched", "fixed", "released").
The trigger is the word or short phrase that most clearly expresses the event, copied EXACTLY from the text (same spelling and case).
Include actual, planned, hypothetical and generic mentions. A sentence may contain several events; list each mention separately, in order of appearance.
Answer with ONLY a JSON list like [{"type": "Attack.Phishing", "trigger": "posing as"}]. If there are none, answer []."""
LOWER = {l.lower(): l for l in LABELS}


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def target(rec):
    return json.dumps([{"type": e["type"], "trigger": e["trigger"]} for e in rec["events"]], ensure_ascii=False)


def pick_shots(train, k=3):
    """Deterministic few-shot set from TRAIN only: shortest segments that greedily cover all 5 types."""
    cands = sorted((r for r in train if r["events"] and len(r["text"]) < 900), key=lambda r: len(r["text"]))
    chosen, covered = [], set()
    while len(chosen) < k:
        best = max(cands, key=lambda r: (len({e["type"] for e in r["events"]} - covered), -len(r["text"])))
        chosen.append(best); cands.remove(best); covered |= {e["type"] for e in best["events"]}
    return chosen


def messages(text, shots=()):
    m = [{"role": "system", "content": SYSTEM}]
    for s in shots:
        m += [{"role": "user", "content": s["text"]}, {"role": "assistant", "content": target(s)}]
    return m + [{"role": "user", "content": text}]


def parse(out):
    """Return (list of (type, trigger), status) with status in {ok, salvaged, failed}."""
    s = re.sub(r"```(?:json)?", "", out).strip()
    a, b = s.find("["), s.rfind("]")
    objs, status = None, "ok"
    if a >= 0 and b > a:
        try:
            objs = json.loads(s[a:b + 1])
        except json.JSONDecodeError:
            objs = None
    if not isinstance(objs, list):
        objs, status = [], "salvaged"
        for m in re.finditer(r"\{[^{}]*\}", s):
            try:
                objs.append(json.loads(m.group(0)))
            except json.JSONDecodeError:
                pass
        if not objs and s.strip() != "[]":
            status = "failed"
    items = []
    for o in objs:
        if isinstance(o, dict) and isinstance(o.get("trigger"), str):
            t = str(o.get("type", ""))
            items.append((LOWER.get(t.lower(), t), o["trigger"]))
    return items, status


def load_model(adapter=None, train=False):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(MODEL)
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype, device_map="auto")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return tok, model


def generate(tok, model, recs, shots, bs, max_new):
    import torch
    tok.padding_side = "left"
    outs = []
    order = sorted(range(len(recs)), key=lambda i: -len(recs[i]["text"]))  # length-bucketed batches
    res = [None] * len(recs)
    for k in range(0, len(order), bs):
        idx = order[k:k + bs]
        prompts = [tok.apply_chat_template(messages(recs[i]["text"], shots), tokenize=False, add_generation_prompt=True) for i in idx]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        for i, seq in zip(idx, g[:, enc["input_ids"].shape[1]:]):
            res[i] = tok.decode(seq, skip_special_tokens=True)
        print(f"  generated {min(k + bs, len(order))}/{len(order)}", flush=True)
    return res


def evaluate(a):
    data = {p: load(os.path.join(a.data, f"{p}.jsonl")) for p in ("train", a.part)}
    recs = data[a.part]
    if a.limit:
        recs = recs[:a.limit]
    shots = pick_shots(data["train"]) if a.mode == "few" else []
    tok, model = load_model(a.adapter)
    t0 = time.time()
    raw = generate(tok, model, recs, shots, a.bs, a.max_new)
    secs = time.time() - t0
    preds, extra, stat = {}, {}, C.Counter()
    for r, o in zip(recs, raw):
        items, st = parse(o)
        ev, bad, ung = ground(r["text"], items)
        preds[r["wnd_id"]] = ev
        extra[r["wnd_id"]] = bad + ung
        stat[f"parse_{st}"] += 1; stat["items"] += len(items); stat["invalid_type"] += bad; stat["ungrounded"] += ung
        stat["truncated_at_max_new"] += len(tok(o)["input_ids"]) >= a.max_new - 1
    res = {"config": vars(a), "shots": [s["wnd_id"] for s in shots], "stats": dict(stat),
           "infer_seconds": round(secs, 1), "sec_per_segment": round(secs / len(recs), 3), "scores": score(recs, preds, extra)}
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f"{a.part}_results.json"), "w"), indent=1)
    json.dump(preds, open(os.path.join(a.out, f"{a.part}_preds.json"), "w"))
    json.dump([{"wnd_id": r["wnd_id"], "raw": o} for r, o in zip(recs, raw)], open(os.path.join(a.out, f"{a.part}_raw.json"), "w"), indent=1)
    s = res["scores"]
    print(f"{a.out} [{a.part}] trigger_cls F1 {s['trigger_cls']['f1']:.4f} (P {s['trigger_cls']['precision']:.3f} R {s['trigger_cls']['recall']:.3f}) "
          f"| id F1 {s['trigger_id']['f1']:.4f} | macro {s['macro_f1']:.4f} | overlap {s['overlap_cls']['f1']:.4f} | {dict(stat)}")


def train(a):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq, set_seed
    set_seed(a.seed)
    tok, model = load_model()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    rows, too_long = [], 0
    for r in load(os.path.join(a.data, "train.jsonl")):
        prompt = tok.apply_chat_template(messages(r["text"]), tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        t_ids = tok(target(r) + tok.eos_token, add_special_tokens=False)["input_ids"]  # eos = <|im_end|>
        ids = p_ids + t_ids
        if len(ids) > a.max_len:
            too_long += 1
            continue
        rows.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(p_ids) + t_ids})
    print(f"train examples {len(rows)} (dropped too long: {too_long}); max len {max(len(x['input_ids']) for x in rows)}")
    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    args = TrainingArguments(output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr, per_device_train_batch_size=a.train_bs,
                             gradient_accumulation_steps=a.accum, lr_scheduler_type="cosine",
                             warmup_steps=max(1, int(0.05 * a.epochs * len(rows) / (a.train_bs * a.accum))),
                             logging_steps=10, save_strategy="steps", save_steps=a.save_steps, report_to=[], seed=a.seed,
                             bf16=bf16, fp16=cuda and not bf16)
    t0 = time.time()
    tr = Trainer(model=model, args=args, train_dataset=Dataset.from_list(rows),
                 data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
    from transformers.trainer_utils import get_last_checkpoint
    last = get_last_checkpoint(a.out) if (a.resume and os.path.isdir(a.out)) else None
    print("resuming from", last) if last else print("starting fresh")
    tr.train(resume_from_checkpoint=last)
    # epoch-boundary checkpoints -> epoch<k>; drop optimizer/scheduler/RNG state to keep adapters small
    import shutil
    spe = -(-len(rows) // (a.train_bs * a.accum))  # optimizer steps per epoch
    for k in range(1, a.epochs + 1):
        src, dst = os.path.join(a.out, f"checkpoint-{k * spe}"), os.path.join(a.out, f"epoch{k}")
        if os.path.isdir(src):
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            os.rename(src, dst)
            for f in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
                if os.path.exists(os.path.join(dst, f)):
                    os.remove(os.path.join(dst, f))
    missing = [k for k in range(1, a.epochs + 1) if not os.path.exists(os.path.join(a.out, f"epoch{k}", "adapter_config.json"))]
    assert not missing, f"adapter checkpoints missing for epochs {missing}; contents: {sorted(os.listdir(a.out))}"
    for d in os.listdir(a.out):  # training finished: remove leftover mid-run checkpoints (optimizer state is large)
        if d.startswith("checkpoint-"):
            shutil.rmtree(os.path.join(a.out, d))
    json.dump({"config": vars(a), "train_seconds_this_session": round(time.time() - t0, 1), "resumed_from": last, "n_train": len(rows),
               "log_history": tr.state.log_history}, open(os.path.join(a.out, "train_log.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "train"])
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["zero", "few"], default="zero")
    ap.add_argument("--adapter")
    ap.add_argument("--part", default="dev")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max_new", type=int, default=768)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--train_bs", type=int, default=1)
    ap.add_argument("--save_steps", type=int, default=22)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
    else:
        evaluate(a)


if __name__ == "__main__":
    main()
