"""Score the *serving* path (regex word split, one request per segment) on the test set.

Training used Stanza words; the API uses a regex splitter. This measures how much that costs.
python scripts/eval_served.py --model models/casie-event-detector --data data/processed --part test
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from eventdet import serve
from eventdet.core import score

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/casie-event-detector")
ap.add_argument("--data", default="data/processed")
ap.add_argument("--part", default="test")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", default="results/served_eval.json")
a = ap.parse_args()

assert serve.load_model(a.model), f"no model at {a.model}"
recs = [json.loads(l) for l in open(os.path.join(a.data, f"{a.part}.jsonl"), encoding="utf-8")]
if a.limit:
    recs = recs[:a.limit]
preds = {r["wnd_id"]: serve.run(r["text"]) for r in recs}
s = score(recs, preds)
res = {"part": a.part, "n_segments": len(recs), "path": "serving (regex words)",
       "trigger_cls": s["trigger_cls"], "trigger_id": s["trigger_id"], "macro_f1": s["macro_f1"]}
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(res, indent=1))
