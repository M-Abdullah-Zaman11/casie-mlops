# Results log (filled in as runs complete)

Split: TextEE split1 (train 699 docs / 5,971 triggers; dev 149 / 1,221; test 149 / 1,268). Primary metric: exact char-span + type micro-F1 (= TextEE trigger_cls).

| ID | Model | Selection (dev) | Dev F1 | Test F1 | Test P / R | Test macro-F1 | Test overlap-F1 |
|---|---|---|---|---|---|---|---|
| E0 | Train-set trigger lexicon | threshold 0.2 (grid 0–0.6) | 0.483 | 0.484 | 0.482 / 0.486 | 0.485 | 0.605 |
| E1 | DistilBERT-cased (66M), 3 seeds | best epoch on dev | 0.584 ± 0.004 | 0.597 ± 0.004 | seed42: 0.564 / 0.644 | 0.601 | seed42: 0.745 |
| E2 | RoBERTa-base (124M), 3 seeds | best epoch on dev | 0.645 ± 0.005 | 0.654 ± 0.004 | seed13: 0.611 / 0.715 | 0.660 | seed13: 0.790 |
| B0 | Qwen2.5-1.5B-Instruct, zero-shot | none (fixed prompt) | n/a (Colab dev run not collected) | 0.025 | 0.026 / 0.024 | 0.034 | 0.074 |
| B1 | Qwen2.5-1.5B-Instruct, 3-shot | none (shots fixed from train) | n/a | 0.016 | 0.010 / 0.035 | 0.037 | 0.059 |
| B2 | Qwen2.5-1.5B-Instruct + LoRA (1 epoch, Kaggle T4) | single epoch | 0.214 | 0.240 | 0.195 / 0.312 | 0.320 | 0.337 |

Grounding ceiling for generative models (gold trigger strings grounded by `core.ground`): dev 0.988, test 0.995 F1.

## Encoder findings (test, best-dev seed per model; analysis_encoders_test.json)

- 95% bootstrap CI over test documents: E0 0.484 [0.454, 0.517] · E1 0.601 [0.571, 0.631] · E2 0.659 [0.631, 0.685].
- Paired bootstrap: E2 − E1 = +0.035 to +0.080; E1 − E0 = +0.086 to +0.147; all P(Δ ≤ 0) < 0.001.
- Errors are about where the span is, not what type it is. E2 has 907 correct, 3 wrong-type at the right span, 181 boundary errors (only 21 are a leading article/possessive; 100 predicted inside gold, 58 containing gold), 176 missed and 393 spurious. trigger_id F1 ≈ trigger_cls F1 (0.661 vs 0.659).
- Recall by realis (E2): Actual 0.741 · Other 0.682 · Generic 0.668.
- Event-free sentences receiving any prediction: E0 18.2% · E1 11.3% · E2 11.4%.
- Manual check of 30 random E2 false positives: about 70% (21/30) look like genuine event mentions missing from the gold annotation (results/fp_adjudication_E2_test.md).
- Training: dev F1 ≈ 0 after epoch 1 (the model first predicts all-O), then plateaus at epochs 5–8. No divergence between seeds. Train time 77 s (E1) and 131 s (E2) on the Colab GPU.
- Selected encoder for the final comparison: **E2 RoBERTa-base, seed 13** (highest dev F1, 0.650).

## SLM findings (test; analysis_slm_test.json)

- Strict F1 95% CI: B0 [0.015, 0.036] · B1 [0.011, 0.022] · B2 [0.212, 0.269]. Paired B2 − B0 = +0.186 to +0.246; B2 − B1 = +0.196 to +0.254; B2 − E0 = −0.278 to −0.208; B2 − E2 = −0.451 to −0.384.
- B2 generated 2,029 items; 811 could not be located (531 repeats of an item already found, 280 never in the text). Post-hoc repeat-free diagnostic: B2 0.286 [0.258, 0.312], B1 0.022, B0 0.026.
- B2 grounded-prediction taxonomy: 395 correct, 35 wrong-type, 161 boundary (114 inside gold), 618 spurious, 668 missed. Training: 66 steps, 66 min on a Kaggle T4, loss 0.44 → 0.24.
- Final report: reports/final_report.md
