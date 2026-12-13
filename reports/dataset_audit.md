# Phase 1 — CASIE Dataset Audit

**Project:** Cybersecurity News Event Detection and Classification Using Fine-Tuned Language Models
**Date:** 4 November 2026
**Verdict:** **PASS, with conditions.** No issue blocks training. Four conditions (§9) must be implemented in Phase 2 and covered by tests.

Script: `scripts/audit_casie.py` (deterministic, read-only). Raw outputs: `reports/audit/` (`audit_stats.json`, `offset_issues.json`, `near_duplicates.json`, `cross_sentence_mentions.json`, `manual_check_sample.tsv`, `trigger_word_annotation_rate.txt`).

---

## 1. Provenance and licensing

| Item | Value |
|---|---|
| CASIE repo | github.com/Ebiquity/CASIE @ `2c8beef56d48e8de6599891c6a5e0e5f0d82e20c` |
| TextEE repo | github.com/ej0cl6/TextEE @ `567baa9bf8461daf9d53c8afc5bbf3938b365dd3` |
| CASIE license | **No LICENSE file.** README asks users to cite the AAAI 2020 paper (or the 2019 IEEE BigData workshop paper). |
| TextEE license | Apache-2.0 |
| Article text | Third-party news articles (2017–2019), presumably copyrighted by their publishers. |

**Implication:** cite CASIE and TextEE. **Do not redistribute the raw articles** in the submission. Ship a download script pinned to the commits above.

## 2. Inventory

| Quantity | Value |
|---|---|
| Annotation files / source files | 1,000 / 1,000 (all JSON parse; one uniform top-level schema) |
| Event mentions (raw) | 8,485 |
| Hoppers (coreference clusters) | 3,903 |
| Documents with zero events | **0** — every document contains at least one event |
| Publication year | 2017: 715 · 2018: 270 · 2019: 15 |
| Document length (words) | min 57 · median 360 · p95 658 · max 1,086 |
| Docs in TextEE | 999 — **doc 10002 is absent from TextEE's token map** and is excluded from all splits (6 events) |

**Offset reference.** Annotation offsets index the JSON `content` field, **not** the `.txt` source file. The `.txt` has different whitespace and markup. `content` is the canonical text. Two documents keep a trailing `</text>` tag inside `content` (21 markup tokens corpus-wide). This is harmless, and no trigger touches it.

**Raw label strings → canonical labels:**

| Raw `type` / `subtype` | Canonical | Mentions |
|---|---|---|
| Attack / Databreach | Attack.Databreach | 1,786 |
| Attack / Phishing | Attack.Phishing | 1,564 |
| Attack / Ransom | Attack.Ransom | 1,585 |
| Vulnerability-related / DiscoverVulnerability | Discover.Vulnerability | 2,132 |
| Vulnerability-related / PatchVulnerability | Patch.Vulnerability | 1,418 |

Every mention maps to one of these 5 labels. There are no unknown types.

## 3. Trigger-offset validation (exact substring test)

| Status | Mentions | Docs | Handling |
|---|---|---|---|
| `content[s:e] == text` | 8,171 (96.3%) | — | Keep |
| Off by one (`content[s-1:e-1] == text`) | 305 | 30 | **Repair (−1).** Every mention in each affected doc is shifted, so this is a systematic per-document error, and TextEE applies the same repair. |
| Irreparable mismatch | 9 | 3 (464, 996, 999) | Drop (TextEE drops them too) |
| Crosses a sentence boundary / not token-aligned | 2 / 10 | — | 1 additional drop (doc 10360); the rest are covered above |

No trigger has edge whitespace or is empty.

**Reproduction check.** I rebuilt TextEE split1's gold as char-offset tuples `(doc, start, end, type)` and compared them with my repaired raw annotations. Result: **8,469 = 8,469**, with zero gold triggers missing on either side. The only extras on the raw side are the 10 dropped mentions. Char-level gold is therefore **bijective with TextEE's token-level gold**: char-offset scoring is equivalent to TextEE's `trigger_id` / `trigger_cls` scoring. TextEE's published per-split statistics also reproduce exactly for all 5 splits.

## 4. Span structure: is BIO valid?

| Check | Result |
|---|---|
| Identical span, same type (duplicates) | **0** |
| Identical span, different type | **0** |
| Nested spans | **0** |
| Crossing spans | **0** |
| Discontinuous triggers | None representable (each nugget is one contiguous span) |

**The 11-tag BIO scheme (B-/I- × 5 types + O) is lossless for this corpus.** No span-based fallback is needed.

**Trigger length.** 55.2% of triggers are multi-word: 1 word 3,801 · 2 words 2,802 · 3 words 1,418 · 4+ words 464. The share varies by type, from Ransom 73% down to Discover 43%. Exact-span evaluation will therefore be sensitive to boundaries.

**Boundary inconsistency (main label-quality finding).** 803 triggers (9.5%) start with a determiner or possessive. 83 head phrases appear both with and without one, for example "ransomware attack" 57 with / 39 without, "breach" 53 / 37, "data breach" 35 / 50, "attack" 71 / 11. This is annotation noise. It caps attainable exact-match F1, and it is why the evaluation must also report **span-overlap** F1 as a secondary diagnostic. The principal metric stays exact.

## 5. Label quality: manual sample

I read 60 random mentions in context (`manual_check_sample.tsv`):
- **Event type:** plausible in 57–60 of 60. The borderline cases are "claims" → Discover.Vulnerability (a claimed zero-day intrusion) and "a deanonymization attack" → Databreach.
- **Boundaries:** inconsistent determiner inclusion, and some extended spans ("came to public", "are also affected").
- **Realis:** at least one clear error ("expect the usual flaws to *be patched*" is labelled Actual and should be Other). Realis is **not a prediction target**, so this only affects realis-stratified analysis.
- **Annotation convention to note:** reporting verbs are sometimes triggers. "said" is a Discover.Vulnerability trigger 75 times.

One malformed realis value (`General`) exists, in doc 10002, which is excluded.

## 6. Class distribution

### 6.1 Event types (TextEE split1 gold, after drops)

| Type | Train | Dev | Test | Test docs containing type |
|---|---|---|---|---|
| Attack.Databreach | 1,257 | 252 | 267 | 66 |
| Attack.Phishing | 1,082 | 257 | 223 | 51 |
| Attack.Ransom | 1,140 | 189 | 253 | 41 |
| Discover.Vulnerability | 1,513 | 310 | 309 | 55 |
| Patch.Vulnerability | 988 | 213 | 216 | 49 |
| **Total** | **5,980** | **1,221** | **1,268** | 149 docs |

**Type imbalance is mild:** max/min = 1.5 overall, and the smallest test class has 216 mentions. That is enough support for stable per-class F1. Class weighting on types is **not** justified a priori.

### 6.2 Where the imbalance actually is

| Level | Positive | Negative | Positive share |
|---|---|---|---|
| Documents | 999 | 0 | 100% |
| Sentences (Stanza, from TextEE) | 6,070 | 10,418 | 36.8% |
| Word tokens inside a trigger | 15,839 | 420,595 | **3.6%** |

The dominant imbalance is **O vs. trigger tokens**, as in the previous project. Token accuracy is meaningless here (predicting all O gives about 96%), so it must never be reported as a result.

**No-event inputs exist only at sentence level.** The corpus has no event-free documents, so in-domain document-level false-positive testing is impossible. Sentence-level FPs (10,418 negative sentences) are the measurable proxy.

Sentences with k events: 0: 10,418 · 1: 4,130 · 2: 1,551 · 3: 325 · 4: 55 · 5+: 9. Multi-event sentences are common (1,940).

### 6.3 Realis (kept for detection, per decision 5)

| Type | Actual | Other | Generic |
|---|---|---|---|
| Attack.Databreach | 1,018 | 304 | 464 |
| Attack.Phishing | 650 | 72 | **842** |
| Attack.Ransom | 744 | 186 | 655 |
| Discover.Vulnerability | 1,831 | 238 | 63 |
| Patch.Vulnerability | 1,010 | 325 | 82 |

Realis is strongly type-correlated: 54% of Phishing triggers are Generic, versus 3% of Discover triggers. Expect generic, advisory-style sentences ("phishing emails typically…") to drive Phishing predictions. Recall will be reported per realis as an analysis axis.

### 6.4 Lexical difficulty

There are 2,882 distinct trigger strings. 92 of them occur with more than one type, covering 769 mentions (9.1%); for example "released" is mostly Patch but also appears as Databreach and Discover, and "the attack" is split across all three Attack types.

More importantly, trigger words are often **not** annotated:

| Word | Occurrences | Inside a trigger |
|---|---|---|
| said | 1,669 | 5% |
| attack | 1,001 | 29% |
| found / fix | 448 / 207 | 39% / 39% |
| phishing / breach | 602 / 379 | 59% / 56% |
| ransom / patched / exploited | 580 / 200 / 206 | 83–85% |

The task is context-dependent, not keyword matching. A train-lexicon baseline (E0) will have high recall but poor precision, and that makes it a useful lower bound.

## 7. Duplicates and leakage

| Pair | Relation | Shingle containment | Split1 placement |
|---|---|---|---|
| 1530 / 1554 | Identical article (same URL) | 1.00 | train / train |
| 10085 / 1520 | Same story, same URL, two versions | 0.94 | train / train |
| 797 / 798 | Near-duplicate | 0.93 | train / train |
| **2663 / 891** | Templated vendor bulletins (Unit 42 May vs Feb 2017) | 0.89 | **train / test** |
| 10059 / 1674 | Same incident, different outlets | 0.71 | train / train |
| 10115/10119, 10230/10340 | Related stories, partial overlap | 0.57–0.59 | train / train |

Same-URL pairs 10073/10074/10075 and 10047/10048 have **different content** (URL metadata errors), so they are not duplicates.

**Cross-split true duplicates per TextEE split:** split1: 1 · split2: 4 · split3: 1 · split4: 2 · split5: 3. **Split1 is the cleanest.**

Temporal distribution is similar across split1 partitions (2017 ≈ 71–74% in each), and TextEE splits are random by document. There is no temporal-shift test; that is a stated limitation.

## 8. TextEE format facts relevant to modeling

- 5 random document-level splits, 701 / 149 / 149 docs each (70/15/15).
- Instances are **segments** (`wnd_id`) of whole sentences, sized to at most 480 RoBERTa-large subtokens. There are 1,483 segments, mean 294 and max 463 words.
- Scoring is **set-based micro P/R/F1** over `(doc, wnd, start, end[, type])`. There are no gold duplicates, so set semantics lose nothing.
- **Not measured here:** subword lengths for DistilBERT, Qwen and other tokenizers. The Hugging Face Hub is unreachable from this workspace. Segments near 463 words may exceed 512 WordPiece tokens. Phase 2 must measure this on the training machine and use a sliding window with stride where needed.

## 9. Decisions and conditions for Phase 2

| # | Decision / condition | Rationale |
|---|---|---|
| D1 | **Gold source:** raw CASIE `content` + nugget offsets, −1 repair for the 30 systematically shifted docs, drop the 10 TextEE-unalignable mentions, exclude doc 10002. Gold = **8,469 mentions** (split1: 5,980 / 1,221 / 1,268). | Identical to TextEE gold, but char-offset based, as the contract requires |
| D2 | **Split:** TextEE **split1** for all model selection and the headline comparison. | Fewest cross-split duplicates; standard benchmark split |
| D3 | **Leakage fix (train-only):** remove **2663** from train (near-duplicate of test doc 891); remove **1554** (exact duplicate of 1530). The test set is untouched. | Train-only change keeps test comparable to TextEE |
| D4 | **Labels:** 5 canonical types, all realis values kept as positives. Realis is stored as metadata for analysis only. | Decision 5 |
| D5 | **Representation:** 11-tag BIO for the encoder; trigger list + code-side grounding for the SLM. | Zero overlaps (§4) |
| D6 | **Evaluation unit:** TextEE segments. **Primary metric:** exact char-span + type micro-F1 (≡ TextEE `trigger_cls`). Secondary: span-only F1, macro-F1, per-type P/R/F1, overlap F1, sentence-level FP rate, recall by realis. | §3 equivalence; §4 boundary noise |
| D7 | **Imbalance:** no type re-weighting by default. O-vs-trigger imbalance is handled by span-level metrics. Weighting or negative-sentence sampling only as a justified, training-only experiment. | §6.1–6.2 |

**Tests required in Phase 2:** (1) every gold span satisfies `text[s:e] == trigger`; (2) the gold set equals TextEE split1 converted to chars (8,469); (3) no document ID appears in more than one split, and 2663/1554 are absent from train; (4) BIO encode → decode round-trip reproduces gold exactly, including after subword windowing.

## 10. Limitations carried forward

- Exact-match F1 ceiling is lowered by inconsistent determiner boundaries (§4).
- Realis labels contain errors (§5) and are used for analysis only.
- No event-free documents exist, so document-level false-positive behaviour on non-cyber news is untested in-domain.
- Articles are from 2017–2019 and the split is random, so temporal generalization is not measured.
- Pretrained LMs may have seen the CASIE articles or repository, which could inflate zero-shot baselines.
