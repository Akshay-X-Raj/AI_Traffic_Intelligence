# Severity classifier — leakage checks (blueprint 10.7), 20 Nov 2026

Data: California US Accidents descriptions, PeMS-BAY test period held out; labels mapping A (Low = Severity 1-2, Medium = 3, High = 4).

1. **Source.** Source1 descriptions are 97 % Low; Source2 40 % Medium; Source3 35 % Medium. Each source writes in its own template style, so a text model can partly learn "which source" instead of "how severe". (A source-only majority rule predicts Low for every source, so it scores the same as the majority baseline, but source *style* still leaks through the words.)
2. **Year.** The Medium share falls from about 37 % (2016-2018) to 0 % (2023): the label's meaning drifts over time. The time split's test period is mostly Low, which inflates its accuracy (0.982).
3. **Duplicate text.** 61 % of random-split test rows have an exact copy in training (32 % for the time split, 0 % for the template split). The template-disjoint split is the honest one.
4. **Keywords** (top logistic-regression features, template-split training texts):
   - High ← "closed between", "closed from", "road closed", "is closed" ("road closed": 62 % High when present);
   - Low ← "incident on" (99 % Low; a Source1 template), "stationary traffic" (100 % Low), "slow traffic" (94 % Low);
   - Medium ← direction phrases "on northbound / southbound / westbound" (Source2 phrasing) and "entry ramp".
   So the TF-IDF model mostly reads template and source cues (closure words, phrasing style), not a general notion of severity.

**Consequence for reporting.** TF-IDF + logistic regression reaches macro-F1 0.763 on the template split (0.767 random, 0.817 time), well above the 0.54-0.60 of the cited BERT study. Following the blueprint, this is reported as evidence of template/source cues in the labels, not as a strong severity model. BERT should be compared with this baseline (if BERT is close to it, the task is solved by keywords) and also evaluated with closure words masked.

## BERT results and the masking check (20 Nov 2026)

On the same 150,000-text training subset and 50,000-text template-disjoint test subset (`results/severity/severity_results.md`):

| Model | Macro-F1 | High-class F1 | High F1 with closure words masked | Macro-F1 masked |
|---|---|---|---|---|
| TF-IDF + LR | 0.769 | 0.507 | 0.175 | 0.658 |
| DistilBERT (1 seed) | 0.852 | 0.713 | 0.424 | 0.754 |
| BERT-base (3 seeds) | **0.852 ± 0.001** | 0.713–0.721 | 0.428–0.446 | 0.758 ± 0.003 |

- BERT beats the keyword baseline by about 0.08 macro-F1, almost entirely through the rare High class (0.71 vs 0.51).
- Replacing closure words with [MASK] in only 1,167 of the 50,000 test texts (2.3 %) cuts High-class recall roughly in half for BERT (0.85 → 0.42) and by three-quarters for TF-IDF (0.88 → 0.22); Medium is unchanged. High severity in this dataset is largely signalled by road-closure wording, and BERT depends on it less than TF-IDF but still strongly.
- DistilBERT matches BERT-base, so the smaller model is enough for the application.
- Macro-F1 0.85 is far above the 0.54–0.60 of the cited study; together with the source and template findings above, report it as "the US Accidents descriptions carry strong template cues for severity", not as general severity understanding.
