"""Re-score generative (SLM) runs from their raw outputs, with bootstrap CIs and paired comparisons.

Two scoring variants, identical for B0/B1/B2:
  strict      (PRIMARY, pre-specified) every invalid-type or ungrounded item counts as a false positive.
  repeat-free (post-hoc DIAGNOSTIC)    ungrounded items that merely repeat an item already grounded in the same
                                       segment (decoding loops) are not counted; items never found in the text
                                       and invalid types still count. Gold has no duplicate spans, so a repeat can
                                       never be a true positive; this isolates 'what it predicts' from 'it loops'.
python scripts/analyze_slm.py
"""
import json, os, random, sys, collections as C
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from eventdet.core import score, ground
from eventdet.slm import parse
from analyze import classify

ROOT = os.path.join(os.path.dirname(__file__), "..")
gold = [json.loads(l) for l in open(os.path.join(ROOT, "data/processed/test.jsonl"), encoding="utf-8")]
BY = {r["wnd_id"]: r for r in gold}
RUNS = {"B0": "results/slm/runs/B0", "B1": "results/slm/runs/B1", "B2": "results/slm/runs/B2_e1"}
ENC = {"E0": "results/E0_lexicon_test_preds.json", "E1": "results/encoder/runs/E1_s42/test_preds.json",
       "E2": "results/encoder/runs/E2_s13/test_preds.json"}


def per_segment(raw_path):
    raw = {x["wnd_id"]: x["raw"] for x in json.load(open(raw_path))}
    preds, ex_strict, ex_free, st = {}, {}, {}, C.Counter()
    for w, o in raw.items():
        items, status = parse(o)
        ev, bad, ung = ground(BY[w]["text"], items)
        preds[w] = ev
        valid = C.Counter((t, s.strip()) for t, s in items if t in ("Attack.Databreach", "Attack.Phishing", "Attack.Ransom", "Discover.Vulnerability", "Patch.Vulnerability"))
        got = C.Counter((e["type"], e["trigger"]) for e in ev)
        never = repeat = 0
        for k, n in valid.items():
            miss = n - got[k]
            if miss > 0:
                if got[k] >= 1: repeat += miss
                else: never += miss
        assert never + repeat == ung, (w, never, repeat, ung)
        ex_strict[w], ex_free[w] = bad + ung, bad + never
        st.update(items=len(items), invalid_type=bad, ungrounded=ung, repeats=repeat, never_found=never, parse_status_nonok=status != "ok")
    return preds, ex_strict, ex_free, dict(st)


def boot(cfgs, pairs, n=1000, seed=0):
    by_doc = C.defaultdict(list)
    for r in gold:
        by_doc[r["doc_id"]].append(r)
    docs = sorted(by_doc)
    rng = random.Random(seed)
    vals = {k: [] for k in cfgs}
    for _ in range(n):
        sample = [r for d in (rng.choice(docs) for _ in docs) for r in by_doc[d]]
        g = [{**r, "wnd_id": f"{r['wnd_id']}#{i}"} for i, r in enumerate(sample)]
        for k, (P, X) in cfgs.items():
            p = {f"{r['wnd_id']}#{i}": P.get(r["wnd_id"], []) for i, r in enumerate(sample)}
            x = {f"{r['wnd_id']}#{i}": (X or {}).get(r["wnd_id"], 0) for i, r in enumerate(sample)}
            vals[k].append(score(g, p, x)["trigger_cls"]["f1"])
    out = {}
    for k, v in vals.items():
        s = sorted(v); out[k] = [s[int(.025 * n)], s[int(.975 * n) - 1]]
    pd = {}
    for a, b in pairs:
        d = sorted(x - y for x, y in zip(vals[a], vals[b]))
        pd[f"{a} - {b}"] = {"lo": d[int(.025 * n)], "hi": d[int(.975 * n) - 1], "p_le_0": sum(x <= 0 for x in d) / n}
    return out, pd


def main():
    R, cfgs = {}, {}
    for name, d in RUNS.items():
        preds, xs, xf, st = per_segment(os.path.join(ROOT, d, "test_raw.json"))
        s_strict, s_free = score(gold, preds, xs), score(gold, preds, xf)
        rep = json.load(open(os.path.join(ROOT, d, "test_results.json")))["scores"]["trigger_cls"]["f1"]
        assert abs(rep - s_strict["trigger_cls"]["f1"]) < 1e-9, (name, rep, s_strict["trigger_cls"]["f1"])  # reproduces notebook score
        R[name] = {"stats": st, "strict": s_strict, "repeat_free": s_free}
        cfgs[name + " strict"] = (preds, xs); cfgs[name + " repeat-free"] = (preds, xf)
    for name, f in ENC.items():
        P = json.load(open(os.path.join(ROOT, f)))
        R[name] = {"strict": score(gold, P)}; cfgs[name] = (P, None)
    cis, paired = boot(cfgs, [("B2 strict", "B0 strict"), ("B2 strict", "B1 strict"), ("B2 strict", "E0"), ("B2 strict", "E2"),
                              ("B2 repeat-free", "E0"), ("B2 repeat-free", "E2"), ("E2", "E0")])
    R["ci95"], R["paired"] = cis, paired
    # error taxonomy and realis recall for B2 (grounded predictions only)
    preds = per_segment(os.path.join(ROOT, RUNS["B2"], "test_raw.json"))[0]
    err = C.Counter()
    for r in gold:
        o, *_ = classify(r["text"], r["events"], preds.get(r["wnd_id"], [])); err += o
    R["B2_error_taxonomy_grounded_preds"] = dict(err)
    json.dump(R, open(os.path.join(ROOT, "results/analysis_slm_test.json"), "w"), indent=1)
    print(f"{'condition':18s} {'F1':>6s} {'P':>6s} {'R':>6s} {'macro':>6s}  95% CI")
    for k in cfgs:
        base, var = (k.split(" ")[0], k.split(" ")[1].replace("-", "_") if " " in k else "strict")
        s = R[base][var]
        print(f"{k:18s} {s['trigger_cls']['f1']:.3f}  {s['trigger_cls']['precision']:.3f}  {s['trigger_cls']['recall']:.3f}  {s['macro_f1']:.3f}  [{cis[k][0]:.3f}, {cis[k][1]:.3f}]")
    for k, v in paired.items(): print(f"paired {k:24s} dF1 [{v['lo']:+.3f}, {v['hi']:+.3f}]  P(d<=0)={v['p_le_0']:.3f}")
    for n in RUNS: print(n, R[n]["stats"])
    print("B2 error taxonomy:", R["B2_error_taxonomy_grounded_preds"])
    print("B2 per-type F1 (strict):", {k[:9]: round(v["f1"], 3) for k, v in R["B2"]["strict"]["per_type"].items()})
    print("B2 per-type F1 (repeat-free):", {k[:9]: round(v["f1"], 3) for k, v in R["B2"]["repeat_free"]["per_type"].items()})


if __name__ == "__main__":
    main()
