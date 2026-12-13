# Cybersecurity News Event Detection and Classification Using Fine-Tuned Language Models

**Muhammad Abdullah · NLP**

**Course project, NLP · Category: Fine-Tuning Small Language Models · Dataset: CASIE · Date: 18 November 2026**

## 1. Task

Given English cybersecurity news text, find every **event trigger** (the word or phrase that expresses an event) and classify it into one of five types: Attack.Databreach, Attack.Phishing, Attack.Ransom, Discover.Vulnerability, Patch.Vulnerability. Several events may occur in one sentence; text with no event yields an empty list. Triggers are exact character spans. This is event detection (trigger identification plus event-type classification), not document classification or NER.

## 2. Data

**CASIE** (Satyapanich, Ferraro & Finin, AAAI 2020): 1,000 news articles from 2017–2019 with event annotations. We used the original annotation files as the source of truth and TextEE (Apache-2.0) only for its sentence segmentation and its published document-level split 1 (70/15/15). Full audit: `reports/dataset_audit.md`.

| Fact from the audit | Value |
|---|---|
| Documents / event mentions | 1,000 / 8,485 (doc 10002 is absent from TextEE and excluded) |
| Offset repair | 30 documents had every trigger offset shifted by one character (repaired, as TextEE does); 10 triggers could not be aligned and were dropped |
| Overlapping, nested or duplicated trigger spans | **0**, so BIO tagging loses nothing |
| Multi-word triggers | 55% |
| Type balance | mild: largest/smallest = 1.5; smallest test class has 216 triggers |
| True imbalance | only 3.6% of words are inside a trigger; 63% of sentences contain no event |
| Duplicates | 2663 is a near-duplicate of test doc 891, and 1554 duplicates 1530: both **removed from training only**. The test set is untouched. |
| License | CASIE has no license file; we cite it and do not redistribute the articles |

Final data: train 699 docs / 1,045 segments / 5,971 triggers; dev 149 / 218 / 1,221; test 149 / 218 / 1,268. Dev and test gold equal TextEE's gold exactly (checked by test). Realis (Actual / Other / Generic) is kept as metadata; all three count as events.

## 3. Evaluation protocol

- **Primary metric:** micro precision/recall/F1 of **exact character span + type** (equivalent to TextEE's trigger-classification score), computed on test segments. Secondary: span-only F1, macro-F1 over types, an overlap-tolerant F1 (diagnostic for boundary noise), per-type scores, 95% bootstrap confidence intervals resampling test documents, and paired bootstrap differences.
- **Selection** used dev only. The test set was scored once per pre-specified model.
- **Generative models:** the model outputs a JSON list of (type, trigger string); code maps each string to its first free exact occurrence in the segment (in text order). With gold strings this grounding reproduces gold at 0.99 F1, so it adds almost no error. **Unparseable, invalid-type and ungrounded outputs are counted as false positives** and reported.
- Token accuracy is never reported: predicting "no event" everywhere already gives about 96%.

## 4. Models

| ID | Model | Training |
|---|---|---|
| E0 | Lexicon baseline: trigger strings from train, threshold chosen on dev | none |
| E1 | DistilBERT-cased (65M), BIO token classification | 3 seeds, best epoch on dev |
| E2 | RoBERTa-base (124M), same pipeline | 3 seeds, best epoch on dev |
| B0 | Qwen2.5-1.5B-Instruct, zero-shot | none |
| B1 | same model, 3-shot (shots fixed from train) | none |
| B2 | same model + LoRA (r=16, α=32, all attention/MLP projections; 18.5M trainable = 1.2%) | 1 epoch (66 steps, effective batch 16, lr 2e-4 cosine, fp16, seed 13) on a Kaggle T4, 66 min; train loss 0.44 → 0.24 |

B0, B1 and B2 share the prompt, output schema, greedy decoding, parser, grounding rule and scorer. B0/B1 are the same pretrained Instruct checkpoint before our adapter, as required. **No prompt tuning was done for B0/B1** (a single prompt written once), so their scores are for that prompt, not an optimized one.

## 5. Results (held-out test, 1,268 gold triggers)

| Model | F1 (95% CI) | P | R | Macro-F1 | Span-only F1 | Overlap F1 |
|---|---|---|---|---|---|---|
| E0 lexicon | 0.484 (0.453–0.517) | 0.482 | 0.486 | 0.485 | 0.492 | 0.605 |
| E1 DistilBERT (seed 42, best dev) | 0.601 (0.571–0.631) | 0.564 | 0.644 | 0.605 | 0.606 | 0.745 |
| **E2 RoBERTa-base (seed 13, best dev)** | **0.659 (0.631–0.685)** | 0.611 | 0.715 | 0.662 | 0.661 | 0.790 |
| B0 Qwen2.5-1.5B zero-shot | 0.025 (0.015–0.036) | 0.026 | 0.024 | 0.034 | 0.029 | 0.074 |
| B1 Qwen2.5-1.5B 3-shot | 0.016 (0.011–0.022) | 0.010 | 0.035 | 0.037 | 0.018 | 0.059 |
| **B2 Qwen2.5-1.5B + LoRA** | **0.240 (0.212–0.269)** | 0.195 | 0.312 | 0.320 | 0.261 | 0.337 |

Across seeds: E1 0.597 ± 0.004, E2 0.654 ± 0.004 (test, n=3). B2 dev F1 is 0.214.

**Per-type F1 (test):** E2: Databreach 0.604, Phishing 0.678, Ransom 0.638, Discover 0.651, Patch 0.742. B2: 0.296, 0.276, 0.328, 0.293, 0.410.

**Paired bootstrap differences in F1:** B2 − B0 = +0.186 to +0.246 and B2 − B1 = +0.196 to +0.254; E2 − E0 = +0.146 to +0.204; B2 − E0 = −0.278 to −0.208; B2 − E2 = −0.451 to −0.384 (all intervals exclude 0).

### The required comparison: base vs fine-tuned

LoRA fine-tuning raised exact-match test F1 of the same model from 0.025 (zero-shot) and 0.016 (3-shot) to 0.240, roughly ten times higher, and the gain is far outside sampling noise. Fine-tuning therefore helps. It does **not** make the small model competitive here: the fine-tuned model is also below the lexicon baseline and far below RoBERTa-base. Few-shot prompting did not help the base model (it generated more unusable output: 3,123 of 4,306 items could not be located in the text).

### Generative-output reliability (test)

| | items generated | invalid type | not locatable in text | of which repeats of an item already found | never in text | outputs cut at length limit | needed JSON repair |
|---|---|---|---|---|---|---|---|
| B0 | 1,156 | 2 | 542 | 101 | 441 | 9 | 17 |
| B1 | 4,306 | 77 | 3,123 | 1,554 | 1,569 | 69 | 76 |
| B2 | 2,029 | 0 | 811 | 531 | 280 | 14 | 16 |

For B2, about two thirds of the unlocatable items are a model repeating the same trigger in a loop (e.g. one trigger listed dozens of times); the rest are triggers not present verbatim in the article. Counting only the never-found items (a **post-hoc diagnostic**, applied identically to all three conditions), B2 F1 rises to 0.286 (0.258–0.312), B1 to 0.022 and B0 to 0.026. This does not change any ranking. Recall is only 0.312: B2 misses 668 of 1,268 gold triggers.

## 6. Error analysis

**Encoder (E2).** Errors are about where a trigger is and whether it counts, not about its type: only 3 predictions have the right span and the wrong type, and span-only F1 (0.661) equals the full score (0.659). Of 181 boundary errors, 100 are predictions inside the gold span ("paid" vs "paid out") and 58 contain it; only 21 are a leading article or possessive, so the article inconsistency found in the audit explains little. Recall by realis: Actual 0.741, Other 0.682, Generic 0.668. 11% of event-free sentences receive a prediction.

**Many false positives look like real events.** In a random sample of 30 E2 false positives (single annotator, not blind), 21 (70%) were plausible event mentions missing from the gold ("the theft", "leaked", "installed the patches", "payment"), 9 were model errors. Exact-match precision therefore understates true precision. This is an estimate from a small sample and was not used to adjust any score (`results/fp_adjudication_E2_test.md`).

**Fine-tuned SLM (B2).** On grounded predictions: 395 correct, 35 right span but wrong type, 161 boundary errors (114 predicted inside the gold span), 618 spurious, 668 missed. Per-type F1 is similar across types (0.28–0.41).

## 7. Limitations

- One dataset, one random document split, no temporal split (articles are 2017–2019). Models pretrained on web text may have seen CASIE; this could affect the base-model scores.
- The SLM was trained for **one epoch with one seed** on a T4 because of time and compute limits; its low score may partly reflect that (not tested), and decoding repetition and the prompt were not tuned. The B2 result should be read as "a short LoRA fine-tune of a 1.5B model", not the ceiling of small language models.
- B0/B1 use one untuned prompt.
- Gold annotation is imperfect (inconsistent boundaries, apparently missing events, some wrong realis labels), which caps exact-match scores.
- No in-domain event-free documents exist, so document-level false-positive behaviour on non-cyber text is not measured. Sentence-level rates are reported instead.
- The 30-item false-positive review was done by one judge.
- No demo application was built (the guidelines make the interface optional).

## 8. Reproducibility

Code: `src/eventdet/` (scorer, BIO conversion, grounding, lexicon, encoder and SLM training/inference), `scripts/` (audit, data preparation, analysis, notebook builders), `tests/` (offset, split, leakage, BIO round-trip, window-merge and scorer tests). Data sources are pinned: CASIE commit `2c8beef…`, TextEE commit `567baa9…`. Colab notebook `01_encoder_colab.ipynb` runs E1/E2; `03_slm_qwen_kaggle.ipynb` runs B0–B2 (`02_slm_qwen_colab.ipynb` runs the same code on Colab). Raw outputs and predictions for every reported run are in `results/`. The article text is not redistributed; the data-preparation script downloads and processes it.

## 9. Course-guideline compliance

| Requirement | How it is met |
|---|---|
| Use pretrained models; no training from scratch | all models are pretrained (DistilBERT, RoBERTa, Qwen2.5-1.5B-Instruct) |
| Fine-tune a small language model with parameter-efficient methods | Qwen2.5-1.5B-Instruct + LoRA |
| Compare base vs fine-tuned on a held-out test set | B0/B1 vs B2, same prompt and scorer, same 218 test segments |
| Small, clean, manageable dataset; no heavy scraping | CASIE (1,000 articles), audited; no scraping |
| Demonstrate methodology and results | audit, leakage control, confidence intervals, error analysis |
| Interface (Streamlit/Gradio) | optional ("may"): not built |
| Register the project; no two groups similar | project registered (confirmed by the student) |

## Sources

- Satyapanich, Ferraro, Finin. CASIE: Extracting Cybersecurity Event Information from Text. AAAI 2020. https://ojs.aaai.org/index.php/AAAI/article/view/6401 (dataset: https://github.com/Ebiquity/CASIE)
- Huang et al. TextEE: Benchmark, Reevaluation, Reflections, and Future Challenges in Event Extraction. https://arxiv.org/pdf/2311.09562 (code: https://github.com/ej0cl6/TextEE)
