# Manual adjudication of 30 random E2 (RoBERTa-base, seed 13) test false positives

Sample: random.seed(7) over all 393 spurious predictions (predictions overlapping no gold trigger).
Judge: single annotator (Claude), not blind to model output; judged against the CASIE type definitions.

Plausible event mention that the gold annotation omits (21/30, 70%):
2 said(vulnerable) · 3 grab (updates) · 4 ransomware demands · 5 PAYMENT · 6 defend · 7 is affected · 8 said ·
9 in place (patches) · 10 eradicate · 11 shared their discovery · 16 leaked · 17 payment · 19 reproduce (the bug) ·
20 release · 21 breach · 22 installed (the patches) · 23 update · 24 ransomware campaigns · 25 the theft ·
26 contained (the flaw) · 27 found

Genuine model error (9/30, 30%):
0 being · 1 purports (malware disguise, not phishing) · 12 crunch · 13 "Phishing" inside a malware name ·
14 "information" (fragment of "information-stealing") · 15 "-2" (fragment of W-2) · 18 disclosed (spyware, not a vulnerability) ·
28 came (fragment) · 29 first (fragment)

Implication: roughly 70% of the model's false positives (95% Wilson interval for 21/30: 52–83%) look like
incomplete gold annotation rather than model error, so exact-match precision understates real precision.
This is an estimate from a small, single-judge sample and is reported as a limitation, not used to adjust any score.
