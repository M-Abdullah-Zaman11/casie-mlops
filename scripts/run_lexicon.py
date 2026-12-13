"""E0 lexicon baseline: pick threshold on dev, report dev and test once. Usage: python scripts/run_lexicon.py"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from eventdet.lexicon import Lexicon
from eventdet.core import score
L = lambda p: [json.loads(l) for l in open(f"data/processed/{p}.jsonl", encoding="utf-8")]
tr, dv, te = L("train"), L("dev"), L("test")
lex = Lexicon().fit(tr)
best = None
for th in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6):
    lex.threshold = th
    f = score(dv, {r["wnd_id"]: lex.predict(r["text"]) for r in dv})["trigger_cls"]["f1"]
    print(f"dev th={th}: F1={f:.4f}"); best = max(best or (f, th), (f, th))
lex.threshold = best[1]
os.makedirs("results", exist_ok=True)
out = {"threshold": best[1]}
for name, recs in (("dev", dv), ("test", te)):
    preds = {r["wnd_id"]: lex.predict(r["text"]) for r in recs}
    out[name] = score(recs, preds)
    json.dump(preds, open(f"results/E0_lexicon_{name}_preds.json", "w"))
json.dump(out, open("results/E0_lexicon.json", "w"), indent=1)
for n in ("dev", "test"):
    s = out[n]; print(n, {k: round(s[k]["f1"], 4) for k in ("trigger_cls", "trigger_id", "overlap_cls")}, "macro", round(s["macro_f1"], 4),
                     "P/R", round(s["trigger_cls"]["precision"], 3), round(s["trigger_cls"]["recall"], 3))
