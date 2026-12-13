"""Phase 1 audit of CASIE (original annotations) against TextEE preprocessing.

Usage:
  python -I audit_casie.py --casie <CASIE/data/annotation> --textee <TextEE/data/preprocessing/casie> \
      --textee_out <processed_data/casie> --out <reports/audit>

Read-only with respect to the input data. Writes JSON stats and TSV example files to --out.
"""
import argparse, json, os, re, random, collections as C
from itertools import combinations

TYPE_MAP = {  # raw (type, subtype) -> canonical label
    ("Attack", "Databreach"): "Attack.Databreach",
    ("Attack", "Phishing"): "Attack.Phishing",
    ("Attack", "Ransom"): "Attack.Ransom",
    ("Vulnerability-related", "DiscoverVulnerability"): "Discover.Vulnerability",
    ("Vulnerability-related", "PatchVulnerability"): "Patch.Vulnerability",
}
TEXTEE_TYPE_MAP = {f"{t}:{s}": v for (t, s), v in TYPE_MAP.items()}
REALIS = {"Actual", "Other", "Generic"}


def load_docs(path):
    docs = {}
    for f in sorted(os.listdir(path)):
        if f.endswith(".json"):
            with open(os.path.join(path, f), encoding="utf-8") as fp:
                docs[f[:-5]] = json.load(fp)
    return docs


def mentions(doc_id, d):
    out = []
    for h in d["cyberevent"]["hopper"]:
        for e in h["events"]:
            n = e["nugget"]
            out.append(dict(doc=doc_id, hopper=h.get("index"), eid=e["index"], s=n["startOffset"], e=n["endOffset"],
                             text=n["text"], type=TYPE_MAP.get((e["type"], e["subtype"]), f"UNMAPPED:{e['type']}:{e['subtype']}"),
                             realis=e["realis"]))
    return out


def offset_status(content, m):
    s, e, t = m["s"], m["e"], m["text"]
    if content[s:e] == t:
        return "exact"
    if content[s - 1:e - 1] == t:
        return "shift-1"
    if content[s + 1:e + 1] == t:
        return "shift+1"
    if content[s:e].strip() == t.strip():
        return "whitespace"
    if content[s:e].lower() == t.lower():
        return "case"
    return "mismatch"


def shingles(text, k=5):
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--casie", required=True)
    ap.add_argument("--textee", required=True)
    ap.add_argument("--textee_out", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = {}
    docs = load_docs(a.casie)
    token_map = json.load(open(os.path.join(a.textee, "token_map.json")))
    seg_map = json.load(open(os.path.join(a.textee, "seg_map.json")))
    splits = {}
    for k in range(1, 6):
        for part in ("train", "dev", "test"):
            for line in open(os.path.join(a.textee, f"split{k}", f"{part}.txt")):
                splits.setdefault(k, {})[line.strip()[:-4]] = part

    # ---------------- 1. inventory ----------------
    allm = []
    for did, d in docs.items():
        allm.extend(mentions(did, d))
    R["n_docs_raw"] = len(docs)
    R["n_docs_textee"] = len(token_map)
    R["docs_missing_from_textee"] = sorted(set(docs) - {k[:-4] for k in token_map})
    R["n_mentions_raw"] = len(allm)
    R["type_counts_raw"] = C.Counter(m["type"] for m in allm)
    R["realis_counts_raw"] = C.Counter(m["realis"] for m in allm)
    R["bad_realis"] = [m for m in allm if m["realis"] not in REALIS]
    R["docs_with_zero_mentions"] = sorted(did for did, d in docs.items() if not mentions(did, d))
    dates = [d["info"].get("date", "") for d in docs.values()]
    R["date_year_counts"] = C.Counter(x[:4] for x in dates)
    R["content_has_markup_tail"] = sum("</text>" in d["content"] for d in docs.values())
    R["doc_len_words"] = sorted(len(d["content"].split()) for d in docs.values())

    # ---------------- 2. offsets ----------------
    st = C.Counter()
    bad_off = []
    for m in allm:
        m["offset_status"] = offset_status(docs[m["doc"]]["content"], m)
        st[m["offset_status"]] += 1
        if m["offset_status"] != "exact":
            c = docs[m["doc"]]["content"]
            bad_off.append({**m, "content_span": c[m["s"]:m["e"]], "context": c[max(0, m["s"] - 30):m["e"] + 30]})
        m["boundary_ws"] = m["text"] != m["text"].strip()
        m["n_words"] = len(m["text"].split())
    R["offset_status"] = st
    R["trigger_has_edge_whitespace"] = sum(m["boundary_ws"] for m in allm)
    R["empty_triggers"] = sum(1 for m in allm if not m["text"].strip())
    R["trigger_word_len"] = C.Counter(min(m["n_words"], 6) for m in allm)  # 6 = 6+
    R["multiword_ratio"] = sum(m["n_words"] > 1 for m in allm) / len(allm)
    R["multiword_by_type"] = {t: round(sum(m["n_words"] > 1 for m in allm if m["type"] == t) /
                                       max(1, sum(m["type"] == t for m in allm)), 3) for t in R["type_counts_raw"]}

    # corrected offsets (apply the same -1 repair TextEE uses), for overlap analysis
    for m in allm:
        m["cs"], m["ce"] = (m["s"] - 1, m["e"] - 1) if m["offset_status"] == "shift-1" else (m["s"], m["e"])

    # ---------------- 3. overlaps / duplicates ----------------
    by_doc = C.defaultdict(list)
    for m in allm:
        by_doc[m["doc"]].append(m)
    ov = C.Counter()
    ov_ex = C.defaultdict(list)
    for did, ms in by_doc.items():
        for x, y in combinations(ms, 2):
            if x["ce"] <= y["cs"] or y["ce"] <= x["cs"]:
                continue
            if (x["cs"], x["ce"]) == (y["cs"], y["ce"]):
                k = "same_span_same_type" if x["type"] == y["type"] else "same_span_diff_type"
            elif (x["cs"] <= y["cs"] and y["ce"] <= x["ce"]) or (y["cs"] <= x["cs"] and x["ce"] <= y["ce"]):
                k = "nested_same_type" if x["type"] == y["type"] else "nested_diff_type"
            else:
                k = "crossing_same_type" if x["type"] == y["type"] else "crossing_diff_type"
            ov[k] += 1
            if len(ov_ex[k]) < 15:
                ov_ex[k].append([did, x["text"], x["type"], x["realis"], x["cs"], x["ce"], y["text"], y["type"], y["realis"], y["cs"], y["ce"]])
    R["overlap_pairs"] = ov
    uniq_span_type = {(m["doc"], m["cs"], m["ce"], m["type"]) for m in allm}
    uniq_span = {(m["doc"], m["cs"], m["ce"]) for m in allm}
    R["unique_span_type_mentions"] = len(uniq_span_type)
    R["unique_spans"] = len(uniq_span)
    # tokens covered by >1 distinct (span,type): BIO-incompatible mentions
    bio_conflict = 0
    for did, ms in by_doc.items():
        cover = C.defaultdict(set)
        for (d2, s, e, t) in {(m["doc"], m["cs"], m["ce"], m["type"]) for m in ms}:
            for i in range(s, e):
                cover[i].add((s, e, t))
        conflicted = set()
        for i, v in cover.items():
            if len(v) > 1:
                conflicted |= v
        bio_conflict += len(conflicted)
    R["mentions_in_bio_conflict(unique span-type)"] = bio_conflict

    # ---------------- 4. lexical ambiguity ----------------
    lex = C.defaultdict(C.Counter)
    for m in allm:
        lex[m["text"].lower().strip()][m["type"]] += 1
    R["n_distinct_trigger_strings"] = len(lex)
    R["top_triggers_by_type"] = {t: C.Counter({k: v[t] for k, v in lex.items() if v[t]}).most_common(15) for t in R["type_counts_raw"]}
    amb = {k: dict(v) for k, v in lex.items() if len(v) > 1}
    R["ambiguous_trigger_strings"] = len(amb)
    R["mentions_with_ambiguous_string"] = sum(sum(v.values()) for v in amb.values())
    R["top_ambiguous"] = sorted(amb.items(), key=lambda kv: -sum(kv[1].values()))[:20]
    R["realis_by_type"] = {t: C.Counter(m["realis"] for m in allm if m["type"] == t) for t in R["type_counts_raw"]}

    # ---------------- 5. TextEE alignment, sentences, tokens ----------------
    in_sent = C.Counter()
    cross = []
    sent_total = sent_pos = tok_total = tok_pos = 0
    sent_events = C.Counter()
    seg_lens = []
    tok_misaligned = 0
    for key, sents in token_map.items():
        did = key[:-4]
        content = docs[did]["content"]
        ms = by_doc.get(did, [])
        starts = {s for sent in sents for s, _ in sent}
        ends = {e for sent in sents for _, e in sent}
        for m in ms:
            if m["cs"] not in starts or m["ce"] not in ends:
                tok_misaligned += 1
        spans = [(sent[0][0], sent[-1][1]) for sent in sents]
        for (ss, se), sent in zip(spans, sents):
            k = sum(1 for m in ms if ss <= m["cs"] and m["ce"] <= se)
            sent_total += 1
            sent_pos += k > 0
            sent_events[min(k, 5)] += 1
            tok_total += len(sent)
            tok_pos += sum(1 for ts, te in sent if any(m["cs"] <= ts and te <= m["ce"] for m in ms))
        for m in ms:
            if not any(ss <= m["cs"] and m["ce"] <= se for ss, se in spans):
                cross.append([did, m["text"], m["type"], m["cs"], m["ce"]])
        for si, ei in seg_map[key]:
            seg_lens.append(sum(len(sents[i]) for i in range(si, ei)))
        R.setdefault("_markup_tokens", 0)
        R["_markup_tokens"] += sum(1 for sent in sents for s, e in sent if "<" in content[s:e] or ">" in content[s:e])
    R["sentences_total"] = sent_total
    R["sentences_with_event"] = sent_pos
    R["sentence_event_count_hist(5=5+)"] = sent_events
    R["tokens_total"] = tok_total
    R["tokens_inside_trigger"] = tok_pos
    R["mentions_crossing_sentence"] = len(cross)
    R["mentions_not_on_textee_token_boundary"] = tok_misaligned
    R["textee_segment_word_len"] = {"max": max(seg_lens), "mean": round(sum(seg_lens) / len(seg_lens), 1), "n": len(seg_lens)}

    # ---------------- 6. TextEE processed output vs raw ----------------
    tx = {}
    for k in range(1, 6):
        tot = C.Counter()
        tx_set = set()
        for part in ("train", "dev", "test"):
            for line in open(os.path.join(a.textee_out, f"split{k}", f"{part}.json")):
                dt = json.loads(line)
                for ev in dt["event_mentions"]:
                    tot[(part, TEXTEE_TYPE_MAP[ev["event_type"]])] += 1
                    tx_set.add((dt["doc_id"], dt["wnd_id"], ev["trigger"]["start"], ev["trigger"]["end"], ev["event_type"]))
        n_raw = sum(len(by_doc[d]) for d in splits[k])
        tx[k] = {"textee_events": sum(tot.values()), "raw_events_in_split_docs": n_raw,
                 "dropped": n_raw - sum(tot.values()), "unique_scored_tuples": len(tx_set),
                 "per_split_type": {p: {t: tot[(p, t)] for t in sorted(TYPE_MAP.values())} for p in ("train", "dev", "test")}}
    R["textee_vs_raw"] = tx

    # ---------------- 7. split1 per-split distribution (raw, deduped span-type) ----------------
    for k in (1,):
        tab = {}
        for part in ("train", "dev", "test"):
            ds = [d for d, p in splits[k].items() if p == part]
            ms = [m for d in ds for m in by_doc[d]]
            tab[part] = {"docs": len(ds), "mentions": len(ms),
                         "type": C.Counter(m["type"] for m in ms),
                         "realis": C.Counter(m["realis"] for m in ms),
                         "docs_per_type": C.Counter(t for d in ds for t in {m["type"] for m in by_doc[d]}),
                         "years": C.Counter(docs[d]["info"].get("date", "")[:4] for d in ds)}
        R[f"split{k}_raw"] = tab

    # ---------------- 8. duplicates ----------------
    urls = C.Counter(d["info"].get("link", "").strip() for d in docs.values())
    titles = C.Counter(d["info"].get("title", "").strip().lower() for d in docs.values())
    R["dup_urls"] = {u: c for u, c in urls.items() if c > 1 and u}
    R["dup_titles"] = {t: c for t, c in titles.items() if c > 1 and t}
    sh = {did: shingles(d["content"]) for did, d in docs.items()}
    near = []
    ids = sorted(sh)
    for i, x in enumerate(ids):
        for y in ids[i + 1:]:
            A, B = sh[x], sh[y]
            if not A or not B:
                continue
            inter = len(A & B)
            if inter == 0:
                continue
            j = inter / len(A | B)
            cont = inter / min(len(A), len(B))
            if j >= 0.3 or cont >= 0.5:
                near.append([x, y, round(j, 3), round(cont, 3), splits[1].get(x, "-"), splits[1].get(y, "-")])
    near.sort(key=lambda r: -r[3])
    R["near_dup_pairs(j>=.3 or containment>=.5)"] = len(near)
    R["near_dup_cross_split1"] = [r for r in near if r[4] != r[5]]
    R["near_dup_exact(j>=.95)"] = [r for r in near if r[2] >= 0.95]

    # ---------------- write ----------------
    json.dump(R, open(os.path.join(a.out, "audit_stats.json"), "w"), indent=1, default=lambda o: dict(o) if isinstance(o, C.Counter) else str(o))
    json.dump(bad_off, open(os.path.join(a.out, "offset_issues.json"), "w"), indent=1)
    json.dump(dict(ov_ex), open(os.path.join(a.out, "overlap_examples.json"), "w"), indent=1)
    json.dump(cross, open(os.path.join(a.out, "cross_sentence_mentions.json"), "w"), indent=1)
    json.dump(near, open(os.path.join(a.out, "near_duplicates.json"), "w"), indent=1)
    random.seed(13)
    sample = random.sample([m for m in allm if m["offset_status"] == "exact"], 60)
    with open(os.path.join(a.out, "manual_check_sample.tsv"), "w") as fp:
        fp.write("doc\ttype\trealis\ttrigger\tcontext\n")
        for m in sample:
            c = docs[m["doc"]]["content"]
            ctx = c[max(0, m["cs"] - 80):m["cs"]] + "[[" + c[m["cs"]:m["ce"]] + "]]" + c[m["ce"]:m["ce"] + 80]
            fp.write(f"{m['doc']}\t{m['type']}\t{m['realis']}\t{m['text']}\t{ctx}\n")
    print("done")


if __name__ == "__main__":
    main()
