"""Phase 2 validation tests. Run: CASIE=<annotation dir> TEXTEE=<preprocessing/casie dir> python -I -m pytest tests -q
(from the project root, with src/ on PYTHONPATH)."""
import json, os, collections as C
import pytest
from eventdet.core import LABELS, events_to_word_tags, word_tags_to_events, ground, score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
TX_MAP = {"Attack:Databreach": "Attack.Databreach", "Attack:Phishing": "Attack.Phishing", "Attack:Ransom": "Attack.Ransom",
          "Vulnerability-related:DiscoverVulnerability": "Discover.Vulnerability",
          "Vulnerability-related:PatchVulnerability": "Patch.Vulnerability"}


def load(part):
    return [json.loads(l) for l in open(os.path.join(PROC, f"{part}.jsonl"), encoding="utf-8")]


@pytest.fixture(scope="module")
def data():
    if not os.path.exists(os.path.join(PROC, "train.jsonl")):
        pytest.skip("data/processed missing: run `dvc repro fetch prepare` (or `dvc pull`) first")
    return {p: load(p) for p in ("train", "dev", "test")}


def test_offsets_exact(data):
    n = 0
    for recs in data.values():
        for r in recs:
            for e in r["events"]:
                assert r["text"][e["start"]:e["end"]] == e["trigger"], (r["wnd_id"], e)
                assert e["type"] in LABELS
                n += 1
    assert n > 8000


def test_offsets_against_original_content(data):
    casie = os.environ.get("CASIE")
    if not casie:
        pytest.skip("CASIE env var not set")
    for recs in data.values():
        for r in recs:
            c = json.load(open(os.path.join(casie, r["doc_id"] + ".json"), encoding="utf-8"))["content"]
            assert c[r["seg_start"]:r["seg_start"] + len(r["text"])] == r["text"]


def test_no_doc_leakage(data):
    docs = {p: {r["doc_id"] for r in recs} for p, recs in data.items()}
    assert not docs["train"] & docs["dev"] and not docs["train"] & docs["test"] and not docs["dev"] & docs["test"]
    assert "2663" not in docs["train"] and "1554" not in docs["train"] and "10002" not in set().union(*docs.values())
    assert "891" in docs["test"]  # test untouched


def test_matches_textee_gold(data):
    """Dev/test gold must equal TextEE split1 gold exactly; train differs only by the two removed docs."""
    tx = os.environ.get("TEXTEE_PROCESSED")
    if not tx:
        pytest.skip("TEXTEE_PROCESSED env var not set")
    for part in ("train", "dev", "test"):
        tex = set()
        for line in open(os.path.join(tx, f"{part}.json")):
            d = json.loads(line)
            if part == "train" and d["doc_id"] in ("2663", "1554"):
                continue
            words = d["tokens"]
            for e in d["event_mentions"]:
                tex.add((d["wnd_id"], e["trigger"]["start"], e["trigger"]["end"], TX_MAP[e["event_type"]]))
        mine = set()
        for r in data[part]:
            for e in r["events"]:
                ws = [i for i, (s, t) in enumerate(r["words"]) if s >= e["start"] and t <= e["end"]]
                mine.add((r["wnd_id"], ws[0], ws[-1] + 1, e["type"]))
        assert mine == tex, (part, len(mine - tex), len(tex - mine))


def test_bio_roundtrip(data):
    for recs in data.values():
        for r in recs:
            tags = events_to_word_tags(r["words"], r["events"])
            dec = word_tags_to_events(r["words"], tags)
            assert [(e["start"], e["end"], e["type"]) for e in dec] == [(e["start"], e["end"], e["type"]) for e in r["events"]]


def test_scorer_perfect_and_empty(data):
    g = data["test"]
    perfect = {r["wnd_id"]: r["events"] for r in g}
    assert score(g, perfect)["trigger_cls"]["f1"] == 1.0
    s = score(g, {})
    assert s["trigger_cls"]["f1"] == 0.0 and s["trigger_cls"]["gold"] == sum(len(r["events"]) for r in g)


def test_scorer_counts_ungrounded_as_fp():
    g = [{"wnd_id": "a", "events": [{"type": LABELS[0], "start": 0, "end": 3}]}]
    s = score(g, {"a": [{"type": LABELS[0], "start": 0, "end": 3}]}, extra_fp={"a": 1})
    assert s["trigger_cls"]["precision"] == 0.5 and s["trigger_cls"]["recall"] == 1.0


def test_grounding():
    text = "they patched it, then patched it again"
    ev, bt, ug = ground(text, [("Patch.Vulnerability", "patched"), ("Patch.Vulnerability", "patched"),
                               ("Patch.Vulnerability", "fixed"), ("Bogus", "x")])
    assert [(e["start"], e["end"]) for e in ev] == [(5, 12), (22, 29)] and ug == 1 and bt == 1


def test_window_decode_recovers_gold(data):
    """One-hot gold logits through subword windowing + merge must reproduce gold spans exactly."""
    tokdir = os.environ.get("TOKENIZER")
    if not tokdir:
        pytest.skip("TOKENIZER env var not set")
    import numpy as np
    from transformers import AutoTokenizer
    from eventdet.train_encoder import windows, decode
    from eventdet.core import TAGS
    tok = AutoTokenizer.from_pretrained(tokdir)
    recs = data["dev"][:60]
    feats = windows(tok, recs, int(os.environ.get("MAXLEN", 128)), 32, True)
    assert any(sum(1 for f in feats if f["rec"] == i) > 1 for i in range(len(recs)))  # windowing exercised
    logits = []
    for f in feats:
        lg = np.zeros((len(f["input_ids"]), len(TAGS)))
        for i, l in enumerate(f["labels"]):
            lg[i, l if l >= 0 else 0] = 1
        logits.append(lg)
    preds = decode(recs, feats, logits)
    assert score(recs, preds)["trigger_cls"]["f1"] == 1.0
