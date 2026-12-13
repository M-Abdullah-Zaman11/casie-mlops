"""E0: train-set trigger lexicon baseline.

For every trigger string seen in train, record its most frequent type and its train
'annotation rate' (annotated occurrences / all word-bounded occurrences in train text).
At inference, tag non-overlapping word-bounded matches, longest string first, for strings
whose rate >= threshold (threshold chosen on dev)."""
import re, collections as C


def _occ(text, s):
    return [m.span() for m in re.finditer(r"(?<!\w)" + re.escape(s) + r"(?!\w)", text, re.I)]


class Lexicon:
    def __init__(self, threshold=0.5, min_count=1):
        self.threshold, self.min_count = threshold, min_count

    def fit(self, recs):
        types = C.defaultdict(C.Counter)
        for r in recs:
            for e in r["events"]:
                types[e["trigger"].lower()][e["type"]] += 1
        occ = C.Counter()
        for r in recs:
            for s in types:
                occ[s] += len(_occ(r["text"], s))
        self.entries = {s: (t.most_common(1)[0][0], sum(t.values()) / max(occ[s], 1), sum(t.values()))
                        for s, t in types.items()}
        return self

    def predict(self, text):
        keep = sorted((s for s, (_, rate, n) in self.entries.items() if rate >= self.threshold and n >= self.min_count),
                      key=lambda s: -len(s))
        used, out = [], []
        for s in keep:
            for a, b in _occ(text, s):
                if all(b <= x or a >= y for x, y in used):
                    used.append((a, b))
                    out.append({"type": self.entries[s][0], "start": a, "end": b, "trigger": text[a:b]})
        return sorted(out, key=lambda e: e["start"])
