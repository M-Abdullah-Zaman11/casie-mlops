"""Error analysis + document-level bootstrap CIs for any set of prediction files.

python scripts/analyze.py --gold data/processed/test.jsonl --token_map <TextEE token_map.json> \
    --run E0=results/E0_lexicon_test_preds.json --run E2=results/encoder/runs/E2_s13/test_preds.json ... \
    --pairs E2:E1 E2:E0 --out results/analysis_test.json

Error taxonomy per gold/pred (greedy one-to-one matching, exact first):
  correct            exact span + type
  wrong_type         exact span, wrong type
  boundary           overlapping span, same type (boundary error); 'determiner' sub-count when the
                     only difference is a leading article/possessive
  boundary_wrong_type overlapping span, different type
  spurious (FP)      prediction overlapping no gold
  missed (FN)        gold overlapping no prediction
Also: recall by realis, FPs in event-free sentences, per-type P/R/F1 with supports.
"""
import argparse, json, random, re, sys, os, collections as C
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from eventdet.core import LABELS, score

DET = re.compile(r"^(a|an|the|this|that|these|those|its|their|his|her|our|your)\s+", re.I)


def classify(text, gold, pred):
    g_left, p_left, out = list(range(len(gold))), list(range(len(pred))), C.Counter()
    pairs = []
    for i in list(g_left):  # exact span
        for j in p_left:
            if (gold[i]["start"], gold[i]["end"]) == (pred[j]["start"], pred[j]["end"]):
                k = "correct" if gold[i]["type"] == pred[j]["type"] else "wrong_type"
                out[k] += 1; pairs.append((k, i, j)); g_left.remove(i); p_left.remove(j); break
    for i in list(g_left):  # overlap
        best = None
        for j in p_left:
            if pred[j]["start"] < gold[i]["end"] and gold[i]["start"] < pred[j]["end"]:
                if best is None or pred[j]["type"] == gold[i]["type"]:
                    best = j
        if best is not None:
            j = best
            k = "boundary" if gold[i]["type"] == pred[j]["type"] else "boundary_wrong_type"
            out[k] += 1; pairs.append((k, i, j)); g_left.remove(i); p_left.remove(j)
            if k == "boundary":
                gs, ps = text[gold[i]["start"]:gold[i]["end"]], text[pred[j]["start"]:pred[j]["end"]]
                if DET.sub("", gs) == DET.sub("", ps):
                    out["boundary_determiner_only"] += 1
                elif gold[i]["start"] <= pred[j]["start"] and pred[j]["end"] <= gold[i]["end"]:
                    out["boundary_pred_inside_gold"] += 1
                elif pred[j]["start"] <= gold[i]["start"] and gold[i]["end"] <= pred[j]["end"]:
                    out["boundary_pred_contains_gold"] += 1
    out["missed"] += len(g_left)
    out["spurious"] += len(p_left)
    return out, pairs, g_left, p_left


def sentences(rec, token_map):
    sents = token_map[rec["doc_id"] + ".txt"]
    a, b = rec["seg_start"], rec["seg_start"] + len(rec["text"])
    return [(s[0][0] - a, s[-1][1] - a) for s in sents if s[0][0] >= a and s[-1][1] <= b]


def bootstrap(gold, preds_a, preds_b=None, n=1000, seed=0):
    by_doc = C.defaultdict(list)
    for r in gold:
        by_doc[r["doc_id"]].append(r)
    docs = sorted(by_doc)
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        sample = [r for d in (rng.choice(docs) for _ in docs) for r in by_doc[d]]
        # duplicate docs need unique wnd ids for set-based scoring
        g, pa, pb = [], {}, {}
        for k, r in enumerate(sample):
            w = f"{r['wnd_id']}#{k}"
            g.append({**r, "wnd_id": w}); pa[w] = preds_a.get(r["wnd_id"], [])
            if preds_b is not None:
                pb[w] = preds_b.get(r["wnd_id"], [])
        fa = score(g, pa)["trigger_cls"]["f1"]
        vals.append(fa - score(g, pb)["trigger_cls"]["f1"] if preds_b is not None else fa)
    vals.sort()
    return {"lo": vals[int(0.025 * n)], "hi": vals[int(0.975 * n) - 1], "mean": sum(vals) / n,
            **({"p_le_0": sum(v <= 0 for v in vals) / n} if preds_b is not None else {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--token_map", required=True)
    ap.add_argument("--run", action="append", required=True, help="NAME=preds.json")
    ap.add_argument("--extra", action="append", default=[], help="NAME=results.json with ungrounded counts (SLM)")
    ap.add_argument("--pairs", nargs="*", default=[])
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--examples", type=int, default=12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gold = [json.loads(l) for l in open(a.gold, encoding="utf-8")]
    tm = json.load(open(a.token_map))
    runs = dict(x.split("=", 1) for x in a.run)
    preds = {k: json.load(open(v)) for k, v in runs.items()}
    R = {}
    for name, P in preds.items():
        err, realis_tot, realis_hit, ex = C.Counter(), C.Counter(), C.Counter(), C.defaultdict(list)
        neg_sent, neg_sent_fp = 0, 0
        for r in gold:
            g, p = r["events"], P.get(r["wnd_id"], [])
            out, pairs, gl, pl = classify(r["text"], g, p)
            err += out
            hit = {i for k, i, j in pairs if k == "correct"}
            for i, e in enumerate(g):
                realis_tot[e["realis"]] += 1; realis_hit[e["realis"]] += i in hit
            ctx = lambda s, e: r["text"][max(0, s - 60):s] + "[[" + r["text"][s:e] + "]]" + r["text"][e:e + 60]
            for k, i, j in pairs:
                if k != "correct" and len(ex[k]) < a.examples:
                    ex[k].append({"wnd": r["wnd_id"], "gold": [g[i]["type"], r["text"][g[i]["start"]:g[i]["end"]]],
                                  "pred": [p[j]["type"], r["text"][p[j]["start"]:p[j]["end"]]], "ctx": ctx(g[i]["start"], g[i]["end"])})
            for i in gl:
                if len(ex["missed"]) < a.examples:
                    ex["missed"].append({"wnd": r["wnd_id"], "gold": [g[i]["type"], r["text"][g[i]["start"]:g[i]["end"]]], "ctx": ctx(g[i]["start"], g[i]["end"])})
            for j in pl:
                if len(ex["spurious"]) < a.examples:
                    ex["spurious"].append({"wnd": r["wnd_id"], "pred": [p[j]["type"], r["text"][p[j]["start"]:p[j]["end"]]], "ctx": ctx(p[j]["start"], p[j]["end"])})
            for s, e in sentences(r, tm):
                if not any(s <= x["start"] and x["end"] <= e for x in g):
                    neg_sent += 1
                    neg_sent_fp += any(s <= x["start"] and x["end"] <= e for x in p)
        sc = score(gold, P)
        R[name] = {"scores": sc, "errors": dict(err),
                   "recall_by_realis": {k: round(realis_hit[k] / realis_tot[k], 4) for k in realis_tot},
                   "event_free_sentences": neg_sent, "event_free_sentences_with_pred": neg_sent_fp,
                   "event_free_sentence_fp_rate": round(neg_sent_fp / neg_sent, 4),
                   "ci95_f1": bootstrap(gold, P, n=a.n_boot), "examples": dict(ex)}
        print(f"{name}: F1 {sc['trigger_cls']['f1']:.4f} CI [{R[name]['ci95_f1']['lo']:.4f}, {R[name]['ci95_f1']['hi']:.4f}] | "
              f"errors {dict(err)} | realis recall {R[name]['recall_by_realis']} | event-free-sentence FP rate {R[name]['event_free_sentence_fp_rate']}")
    R["paired"] = {}
    for pr in a.pairs:
        x, y = pr.split(":")
        R["paired"][pr] = bootstrap(gold, preds[x], preds[y], n=a.n_boot)
        print(f"paired {x} - {y}: ΔF1 95% CI [{R['paired'][pr]['lo']:+.4f}, {R['paired'][pr]['hi']:+.4f}], P(Δ<=0)={R['paired'][pr]['p_le_0']:.3f}")
    json.dump(R, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
