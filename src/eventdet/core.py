"""Shared label schema, word-level BIO conversion, grounding and scoring.

All spans are half-open character offsets relative to a segment's `text`.
Scoring is set-based micro P/R/F1 over (wnd_id, start, end[, type]); this is equivalent to
TextEE's trigger_id / trigger_cls because gold has no duplicate spans (audit §3-4).
"""
import collections as C

LABELS = ["Attack.Databreach", "Attack.Phishing", "Attack.Ransom", "Discover.Vulnerability", "Patch.Vulnerability"]
TAGS = ["O"] + [f"{p}-{l}" for l in LABELS for p in ("B", "I")]
TAG2ID = {t: i for i, t in enumerate(TAGS)}


# ---------------- BIO over words ----------------
def events_to_word_tags(words, events):
    tags = ["O"] * len(words)
    for ev in events:
        idx = [i for i, (s, e) in enumerate(words) if s >= ev["start"] and e <= ev["end"]]
        if not idx or words[idx[0]][0] != ev["start"] or words[idx[-1]][1] != ev["end"]:
            raise ValueError(f"event not word-aligned: {ev}")
        if any(tags[i] != "O" for i in idx):
            raise ValueError(f"overlapping events: {ev}")
        tags[idx[0]] = f"B-{ev['type']}"
        for i in idx[1:]:
            tags[i] = f"I-{ev['type']}"
    return tags


def word_tags_to_events(words, tags, text=None):
    """Decode BIO; an I- tag that does not continue a same-type span starts a new span (lenient)."""
    out, cur = [], None
    for (s, e), t in zip(words, tags):
        if t == "O":
            cur = None
            continue
        p, lab = t.split("-", 1)
        if p == "I" and cur is not None and cur["type"] == lab:
            cur["end"] = e
        else:
            cur = {"type": lab, "start": s, "end": e}
            out.append(cur)
    if text is not None:
        for ev in out:
            ev["trigger"] = text[ev["start"]:ev["end"]]
    return out


# ---------------- grounding for generative output ----------------
def _find_free(text, s, start, used):
    i = text.find(s, start)
    while i >= 0 and not all(i + len(s) <= a or i >= b for a, b in used):
        i = text.find(s, i + 1)
    return i


def ground(text, items):
    """Map [(type, trigger_string)], listed in text order, to char spans. Each string takes its first
    free (non-overlapping) exact occurrence after the previous match; if none, its first free occurrence
    anywhere. With gold strings this reproduces gold at F1 0.99 (dev/test).
    Returns (events, n_invalid_type, n_ungrounded)."""
    used, out, bad_type, ungrounded, cur = [], [], 0, 0, 0
    for typ, trig in items:
        if typ not in LABELS:
            bad_type += 1
            continue
        trig = (trig or "").strip()
        i = _find_free(text, trig, cur, used) if trig else -1
        if i < 0 and trig:
            i = _find_free(text, trig, 0, used)
        if i < 0:
            ungrounded += 1
            continue
        used.append((i, i + len(trig)))
        out.append({"type": typ, "trigger": trig, "start": i, "end": i + len(trig)})
        cur = i + len(trig)
    return out, bad_type, ungrounded


# ---------------- scoring ----------------
def _prf(m, p, g):
    P = m / p if p else 0.0
    R = m / g if g else 0.0
    return {"precision": P, "recall": R, "f1": 2 * P * R / (P + R) if P + R else 0.0, "match": m, "pred": p, "gold": g}


def score(gold_recs, pred_by_wnd, extra_fp=None):
    """gold_recs: records with wnd_id/events. pred_by_wnd: {wnd_id: [events]}.
    extra_fp: {wnd_id: n} predictions that could not be grounded; counted as false positives."""
    G_cls, P_cls, G_id, P_id = set(), set(), set(), set()
    for r in gold_recs:
        w = r["wnd_id"]
        for e in r["events"]:
            G_cls.add((w, e["start"], e["end"], e["type"])); G_id.add((w, e["start"], e["end"]))
        for e in pred_by_wnd.get(w, []):
            P_cls.add((w, e["start"], e["end"], e["type"])); P_id.add((w, e["start"], e["end"]))
    n_extra = sum((extra_fp or {}).values())
    res = {"trigger_cls": _prf(len(G_cls & P_cls), len(P_cls) + n_extra, len(G_cls)),
           "trigger_id": _prf(len(G_id & P_id), len(P_id) + n_extra, len(G_id)),
           "per_type": {}}
    for l in LABELS:
        g = {x for x in G_cls if x[3] == l}; p = {x for x in P_cls if x[3] == l}
        res["per_type"][l] = _prf(len(g & p), len(p), len(g))
    res["macro_f1"] = sum(v["f1"] for v in res["per_type"].values()) / len(LABELS)
    # overlap (lenient) span+type match: diagnostic for boundary noise
    gold_by = C.defaultdict(list)
    for (w, s, e, t) in G_cls:
        gold_by[w].append((s, e, t))
    m = 0
    taken = set()
    for (w, s, e, t) in sorted(P_cls):
        for g in gold_by[w]:
            if (w, g) not in taken and g[2] == t and s < g[1] and g[0] < e:
                taken.add((w, g)); m += 1; break
    res["overlap_cls"] = _prf(m, len(P_cls) + n_extra, len(G_cls))
    # sentence/segment-free FP proxy: predictions in segments with no gold events
    neg = [r["wnd_id"] for r in gold_recs if not r["events"]]
    res["preds_in_eventless_segments"] = sum(len(pred_by_wnd.get(w, [])) for w in neg)
    res["n_ungrounded_or_invalid"] = n_extra
    return res
