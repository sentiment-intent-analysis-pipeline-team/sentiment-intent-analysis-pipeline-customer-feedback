# FeedbackPulse: machine learning report

Model version 2.0, trained 10 December 2026. Code: `fp-ml-dev` (`ml/`, `backend/`). All numbers are produced by `python ml/evaluate.py`; the original system is the code and models at commit `d1aef61`.

## 1. Tasks

| Task | Output | Shown to users as |
|---|---|---|
| Sentiment | positive, neutral, negative | Sentiment |
| Feedback type | complaint, praise, suggestion, query, mixed | **Intent** |
| Topic | 114 support topics (field `intent`) | Topic (admin and Streamlit) |

`mixed` is not a trained class. It is decided by combining the parts of a message (section 6).

## 2. Data, sources and licensing

| Source | Used for | Licence as published (checked December 2026) |
|---|---|---|
| `cardiffnlp/tweet_eval`, sentiment | sentiment | Collection licence "unknown"; sentiment subset CC BY 3.0, subject to Twitter's terms |
| BANKING77 (`mteb/banking77`) | topic | Original (PolyAI) CC BY 4.0; mirror tagged MIT |
| `bitext/Bitext-customer-support-llm-chatbot-training-dataset` | topic | CDLA-Sharing-1.0 |
| `rjac/e-commerce-customer-support-qa` (human-audited subset) | new e-commerce topics | Tagged MIT; the card text says details are still needed |
| `rescommons/Ecom-Chatbot-Finetuning-Dataset` | not used in training | Tagged MIT, same caveat |
| Project feedback-type file | feedback type | Written within the project |
| `ml/data/authored_*.txt` (355 lines) | sentiment, feedback type | **Synthetic**, written by the AI assistant during this work |
| Zenodo 10.5281/zenodo.11098571 (app reviews) | **not used** | The record currently shows CC BY 4.0, but an earlier project note recorded a concern. Confirm before any use |

Datasets and experiment files are not committed to Git.

## 3. Splits and leakage control

- The original notebook's 80/20 split (seed 42) is rebuilt so the 20% is data the original model never saw.
- Test rows whose text also appears in training are removed (54 sentiment rows).
- The remaining 80% is split into train, calibration and validation **by text group**, so identical texts cannot cross parts.
- The challenge set (section 8) was written and its checksum recorded before training. Training sentences identical or very similar to it are removed (1 removed). Rules were developed against a separate 28-item development set.

| Part | Sentiment | Topic | Feedback type |
|---|---|---|---|
| Train | 29,196 tweets + 579 authored (weight 6) | 23,726 | 703 (5-fold cross-validation) |
| Calibration | 3,645 | 3,004 | inside cross-validation |
| Validation | 3,651 | 2,916 | inside cross-validation |
| Test | 9,069 | 6,517 | challenge set |

Feedback-type classes: complaint 216, praise 189, query 148, suggestion 150.

## 4. Preprocessing and normalisation

1. `normalize.py` (existing): slang, emoji and spelling normalisation.
2. `textprep.clean_for_sentiment`: lower-cases, removes links and handles, expands "n't" to "not", **keeps negation words, "!" and "?"**.
3. `textprep.light_clean`: for feedback type and topic; keeps stopwords and question marks.
4. `textprep.input_quality`: marks empty text, non-English text (non-Latin letters, or several common words of another language and no English ones), gibberish, and filler such as "ok" or "hmm". Such input is returned as neutral with 0 confidence and flagged. This check was added after the evaluation; re-running the evaluation gave identical metrics.

## 5. Models

All are TF-IDF features (word 1-2 grams plus character 3-5 grams) with a linear classifier, chosen so the service fits the 512 MB free hosting tier.

**Sentiment**, selected on validation macro F1:

| Candidate | Accuracy | Macro F1 |
|---|---|---|
| Word TF-IDF + logistic regression | 0.6541 | 0.6327 |
| Word+char + logistic regression | 0.6565 | 0.6358 |
| **Word+char + linear SVM** | 0.6637 | 0.6377 |
| Word+char + Complement NB | 0.6201 | 0.6010 |

**Feedback type**, 5-fold cross-validation:

| Candidate | Accuracy | Macro F1 |
|---|---|---|
| Original recipe | 0.7966 | 0.8132 |
| Word+char + logistic regression | 0.8179 | 0.8327 |
| **Word+char + linear SVM** | 0.8293 | 0.8437 |
| Word+char + Complement NB | 0.8051 | 0.8150 |

**Topic**, validation:

| Candidate | Accuracy | Macro F1 |
|---|---|---|
| Lemmatised word TF-IDF (original style) | 0.9414 | 0.8621 |
| **Light cleaning, word+char** | 0.9684 | 0.9087 |

Eight e-commerce topics were added (cart_or_checkout_issue, damaged_item_received, discount_or_coupon_issue, order_not_received, product_information_request, product_quality_issue, product_search_or_availability, return_item). Four with fewer than 14 examples were left out.

## 6. Sentence and aspect analysis, mixed opinions

`backend/aspects.py` is rule-based on top of the models:

1. Split into sentences and at contrast words ("but", "although", "however").
2. Each part is scored by the same models and given an aspect from a keyword list (delivery, product, packaging, price, support, app/website and others), plus checks for requests and questions.
3. Combine:
   - If a reversal makes the writer's verdict clear, the later opinion wins.
   - If one side is at least 2 times stronger, that side wins.
   - Otherwise the result is **neutral sentiment, mixed intent**.
4. The per-part results are returned in `aspects`.

Actual output from the running system:

> "Delivery was late but the product is excellent. Please improve the packaging."
> Overall: **neutral / mixed**, 58% (combined from parts)

| Part | Aspect | Sentiment | Intent |
|---|---|---|---|
| Delivery was late | Delivery | negative | complaint |
| the product is excellent. | Product | positive | praise |
| Please improve the packaging. | Packaging | neutral | suggestion |

## 7. Confidence and calibration

Confidence is the calibrated probability of the label that is reported. Each result states its source: `model`, `rule` (a language rule overrode the model), `clause_analysis` (derived from the parts; not a direct model output) or `insufficient_input`.

| Model | Method chosen | Alternatives (log loss, lower is better) |
|---|---|---|
| Sentiment | sigmoid, 0.7259 | isotonic 0.7351, temperature 0.7523 |
| Feedback type | temperature, 0.4577 | sigmoid 0.4727 |
| Topic | temperature (T = 0.636), 0.1176 | uncalibrated 0.1792 |

Held-out calibration:

| Measure | Sentiment old | Sentiment new | Topic old | Topic new |
|---|---|---|---|---|
| Expected calibration error | 0.0364 | **0.0172** | 0.1637 | **0.0036** |
| Brier score | 0.4811 | **0.4372** | 0.1330 | **0.0557** |

![Sentiment reliability](figures/reliability_sentiment.png)
![Topic reliability](figures/reliability_topic.png)

**Review flag.** Results below a threshold (sentiment 0.59, feedback type 0.50), set by a rule, or unreadable are flagged. On the challenge set, sentiment accuracy was 95.5% for unflagged items and 64.4% for the 45 flagged ones; intent 95.3% against 69.8% (43 flagged). So the flag points at the weaker results.

## 8. Results

### 8.1 Held-out tweets, sentiment (n = 9,069)

| Metric | Original | New |
|---|---|---|
| Accuracy | 62.8% | **66.7%** |
| Macro F1 | 60.8% | **61.8%** |
| Weighted F1 | 63.2% | **66.0%** |

McNemar: 1,309 fixed, 959 broken, p = 2.1e-13.

Confusion matrices (rows true, columns predicted: negative, neutral, positive):

| | Original | | | New | | |
|---|---|---|---|---|---|---|
| negative | 844 | 391 | 181 | 525 | 695 | 196 |
| neutral | 748 | 2479 | 872 | 252 | 3152 | 695 |
| positive | 285 | 893 | 2376 | 84 | 1098 | 2372 |

**Trade-off to state openly:** on tweets the new model finds fewer of the negative ones (recall about 37%, previously 60%) but is wrong less often when it says negative (precision about 61%, previously 45%). Neutral recall rose from about 60% to 77%. The macro F1 gain on tweets is small.

### 8.2 Held-out support queries, topic (n = 6,517)

Accuracy 94.4% to **96.4%**, macro F1 87.6% to **91.2%**, p = 6.4e-17. New e-commerce labels: 81.1% accuracy on only 37 items, 27% of them synthetic.

### 8.3 Challenge set (customer feedback, end to end)

111 hard sentences covering mixed opinions, negation, sarcasm and context. **It was written by the AI assistant, not by independent annotators**, and frozen before training. It is not a benchmark and the numbers should not be generalised.

| Task | n | Original | New | Original macro F1 | New macro F1 | McNemar p |
|---|---|---|---|---|---|---|
| Sentiment | 111 | 67.6% | **82.9%** | 66.4% | **81.3%** | 0.0023 |
| Intent | 107 | 62.6% | **85.0%** | 62.4% | **88.7%** | 0.000019 |

Correct answers by category (original to new):

| Category | n | Sentiment | Intent |
|---|---|---|---|
| Mixed | 16 | 8 to 14 | 6 to 14 |
| Mixed with a dominant side | 5 | 2 to 3 | 2 to 3 |
| Negation | 14 | 7 to 10 | 7 to 12 |
| **Sarcasm** | 8 | **4 to 3** | **3 to 3** |
| Context | 8 | 4 to 5 | 4 to 5 |
| Question | 10 | 10 to 10 | 10 to 10 |
| Suggestion | 8 | 7 to 8 | 5 to 8 |
| Praise | 5 | 4 to 5 | 5 to 5 |
| Complaint | 5 | 4 to 4 | 5 to 4 |
| Question + complaint | 4 | 3 to 4 | 2 to 4 |
| Praise + suggestion | 4 | 3 to 3 | 1 to 3 |
| Gen Z slang | 10 | 9 to 10 | 8 to 10 |
| E-commerce | 10 | 7 to 10 | 9 to 10 |
| Neutral facts | 4 | 3 to 3 | - |

![Original sentiment](figures/confusion_challenge_sentiment_old.png)
![New sentiment](figures/confusion_challenge_sentiment_new.png)
![Original intent](figures/confusion_challenge_intent_old.png)
![New intent](figures/confusion_challenge_intent_new.png)

### 8.4 Development sets (not independent evidence)

The 94-item Gen Z set and 30-item set guided earlier development: sentiment 95.7% to 100% and 90% to 100%. They only show nothing regressed.

## 9. Error analysis

| Failure | Example | Result | Likely cause |
|---|---|---|---|
| Sarcasm | "Brilliant, the app logged me out again right before the payment went through." | positive | Bag-of-words features follow the positive word |
| Implied judgement | "The ad promised a full day of battery. I get two hours." | positive | Needs world knowledge |
| Negated praise | "This is not what I would call good service." | positive | Negation far from the word it changes |
| Litotes | "Not bad at all, actually really pleased with it." | negative | Same |
| Minor flaw in strong praise | "One tiny scratch on the lid, otherwise ... the best purchase ..." | negative | Combining rule over-weights the flaw |
| Mixed without clear contrast | "Great prices, terrible customer support." | negative | Comma, no contrast word, so not split |

These errors were **not** used to tune the system.

## 10. Cost

| | Original | New |
|---|---|---|
| Memory after loading | 328.5 MB | 345.5 MB (limit 512 MB) |
| Time per text on the development PC | about 10-15 ms | about 40-55 ms |

## 11. Limitations and next steps

- English only. Sarcasm is not solved.
- Sentiment training data is mostly tweets, not customer feedback.
- Feedback-type data is small and partly synthetic.
- Aspect detection uses keyword lists.
- Needed next: an independently labelled set of real customer feedback (two annotators, agreement reported); then compare a small transformer (for example DistilBERT) on better hosting.

## 12. Reproduce

```bash
pip install -r requirements-dev.txt
python ml/train.py
python ml/evaluate.py
python -m pytest tests
```

Training needs the local `data/` folder. The e-commerce rows are read from the original research folder (`FP_RESEARCH_DATA` overrides the path).
