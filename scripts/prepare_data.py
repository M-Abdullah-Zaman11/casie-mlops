"""Phase 2: build canonical, char-offset segment records from original CASIE + TextEE split1 segmentation.

Usage:
  python -I scripts/prepare_data.py --casie <CASIE/data/annotation> --textee <TextEE/data/preprocessing/casie> --out data/processed

Output: data/processed/{train,dev,test}.jsonl, one record per TextEE segment:
  {doc_id, wnd_id, split, seg_start, text,
   words: [[s,e],...]            # TextEE/Stanza word offsets, relative to `text`
   events: [{type, trigger, start, end, realis}]}   # half-open char offsets relative to `text`
plus data/processed/manifest.json (counts, exclusions, source commits).
"""
import argparse, json, os, collections as C

TYPE_MAP = {
    ("Attack", "Databreach"): "Attack.Databreach",
    ("Attack", "Phishing"): "Attack.Phishing",
    ("Attack", "Ransom"): "Attack.Ransom",
    ("Vulnerability-related", "DiscoverVulnerability"): "Discover.Vulnerability",
    ("Vulnerability-related", "PatchVulnerability"): "Patch.Vulnerability",
}
LABELS = sorted(TYPE_MAP.values())
SPLIT = "split1"
EXCLUDE_ALL = {"10002"}                 # absent from TextEE token map
EXCLUDE_TRAIN = {"2663", "1554"}        # 2663 ~ test doc 891; 1554 == 1530 (audit §7)


def repair(content, s, e, text):
    """Return corrected (s, e) or None. Mirrors TextEE: exact, else the systematic -1 shift."""
    if content[s:e] == text:
        return s, e
    if content[s - 1:e - 1] == text:
        return s - 1, e - 1
    return None


def build(casie, textee):
    token_map = json.load(open(os.path.join(textee, "token_map.json")))
    seg_map = json.load(open(os.path.join(textee, "seg_map.json")))
    split_of = {}
    for part in ("train", "dev", "test"):
        for line in open(os.path.join(textee, SPLIT, f"{part}.txt")):
            split_of[line.strip()[:-4]] = part

    records, drops = C.defaultdict(list), C.Counter()
    for doc_id in sorted(split_of, key=lambda x: int(x)):
        part = split_of[doc_id]
        if doc_id in EXCLUDE_ALL or (part == "train" and doc_id in EXCLUDE_TRAIN):
            drops["excluded_docs"] += 1
            continue
        d = json.load(open(os.path.join(casie, doc_id + ".json"), encoding="utf-8"))
        content = d["content"]
        sents = token_map[doc_id + ".txt"]
        starts = {s for sent in sents for s, _ in sent}
        ends = {e for sent in sents for _, e in sent}
        segs = []
        for si, ei in seg_map[doc_id + ".txt"]:
            words = [w for i in range(si, ei) for w in sents[i]]
            segs.append({"start": words[0][0], "end": words[-1][1], "words": words, "events": []})
        for h in d["cyberevent"]["hopper"]:
            for ev in h["events"]:
                n = ev["nugget"]
                fixed = repair(content, n["startOffset"], n["endOffset"], n["text"])
                if fixed is None:
                    drops["offset_mismatch"] += 1
                    continue
                s, e = fixed
                if s not in starts or e not in ends:
                    drops["not_word_aligned"] += 1
                    continue
                seg = next((g for g in segs if g["start"] <= s and e <= g["end"]), None)
                if seg is None:
                    drops["crosses_segment"] += 1
                    continue
                seg["events"].append({"type": TYPE_MAP[(ev["type"], ev["subtype"])], "trigger": n["text"],
                                      "start": s - seg["start"], "end": e - seg["start"], "realis": ev["realis"]})
        for i, g in enumerate(segs):
            g["events"].sort(key=lambda x: (x["start"], x["end"]))
            records[part].append({
                "doc_id": doc_id, "wnd_id": f"{doc_id}_{i}", "split": part, "seg_start": g["start"],
                "text": content[g["start"]:g["end"]],
                "words": [[a - g["start"], b - g["start"]] for a, b in g["words"]],
                "events": g["events"]})
    return records, drops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--casie", required=True)
    ap.add_argument("--textee", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    records, drops = build(a.casie, a.textee)
    man = {"split": SPLIT, "labels": LABELS, "exclude_all": sorted(EXCLUDE_ALL), "exclude_train": sorted(EXCLUDE_TRAIN),
           "dropped": dict(drops), "parts": {}}
    for part, recs in records.items():
        with open(os.path.join(a.out, f"{part}.jsonl"), "w", encoding="utf-8") as fp:
            for r in recs:
                fp.write(json.dumps(r, ensure_ascii=False) + "\n")
        evs = [e for r in recs for e in r["events"]]
        man["parts"][part] = {"docs": len({r["doc_id"] for r in recs}), "segments": len(recs), "events": len(evs),
                              "types": dict(C.Counter(e["type"] for e in evs)),
                              "realis": dict(C.Counter(e["realis"] for e in evs))}
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
